"""Model shapes, parameter counts and FLOP accounting for the scaling study.

Parameter conventions (all three are recorded for every run):

* ``n_body``  - parameters inside the Transformer blocks plus the final RMSNorm. This is
  Kaplan et al.'s (2020) "non-embedding" N.
* ``n_head``  - the output projection (vocab x d_model). The A1 model does not tie it to
  the input embedding.
* ``n``       - ``n_body + n_head``. This is what ``TransformerLM.num_params()`` returns
  (it subtracts only the input embedding table) and what the A1 README calls
  "non-embedding". It is the N used for the compute budget, C = 6 N D.

Why include the output head in N: every parameter that takes part in a matrix multiply
costs about 6 FLOPs per token (2 forward, 4 backward). The input embedding is a table
lookup, so it costs nothing; the output head is a (d_model x vocab) matmul and is a large
share of the compute of a tiny model (for d_model = 128 it is more than half of all
matmul FLOPs). Leaving it out, as Kaplan did, makes small models look cheaper than they
are; Pearce & Song (2024) argue this is a main reason Kaplan's N_opt exponent came out
larger than Chinchilla's. The analysis also refits with ``n_body`` to show how much this
choice moves the exponents.

Attention-score FLOPs (QK^T and AV, which have no parameters) are *not* in the budget, to
keep the standard 6ND definition. They are reported per run; at context 256 they are a
few percent to ~15% of 6ND for these shapes.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

VOCAB = 10_000
CONTEXT = 256
HEAD_DIM = 32  # same head size as the A1 model (d_model 512, 16 heads)


def swiglu_dff(d_model: int) -> int:
    """d_ff ~= 8/3 d_model, rounded up to a multiple of 64 (A1 rounded down: 512 -> 1344; here 512 -> 1408)."""
    return int(-(-(8 * d_model / 3) // 64) * 64)


@dataclass(frozen=True)
class Shape:
    d_model: int
    layers: int

    @property
    def heads(self) -> int:
        return max(1, self.d_model // HEAD_DIM)

    @property
    def d_ff(self) -> int:
        return swiglu_dff(self.d_model)

    @property
    def n_body(self) -> int:
        d, f = self.d_model, self.d_ff
        per_layer = 4 * d * d + 3 * d * f + 2 * d  # q,k,v,o + SwiGLU w1,w2,w3 + two RMSNorm gains
        return self.layers * per_layer + d  # + final RMSNorm

    @property
    def n_head(self) -> int:
        return VOCAB * self.d_model

    @property
    def n(self) -> int:
        return self.n_body + self.n_head

    def attn_flops_per_token(self, context: int = CONTEXT) -> float:
        """Forward QK^T and AV cost 2*T*d each per token per layer (the full T x T matrix is
        computed, the causal mask doesn't save work here); x3 for forward + backward."""
        return 3 * self.layers * 4 * context * self.d_model

    def as_dict(self) -> dict:
        return {**asdict(self), "heads": self.heads, "d_ff": self.d_ff,
                "n_body": self.n_body, "n_head": self.n_head, "n": self.n}


# A ladder of shapes with roughly constant aspect ratio (d_model / layers between ~30 and
# ~85). Kaplan et al. found loss depends only weakly on shape at fixed N in this range, so
# the study varies N along one path instead of searching shapes.
LADDER = [
    Shape(32, 2),   # added after the first 3e13 profile had its minimum at its smallest model
    Shape(48, 2),   # one head of size 48 (48 is not a multiple of HEAD_DIM)
    Shape(64, 2),
    Shape(96, 2),
    Shape(128, 3),
    Shape(160, 3),
    Shape(192, 4),
    Shape(256, 4),
    Shape(320, 5),
    Shape(384, 6),
    Shape(448, 6),
    Shape(512, 7),
    Shape(576, 8),
    Shape(640, 8),
]


def shape_by_name(name: str) -> Shape:
    d, l = name.split("x")
    return Shape(int(d), int(l))


def shape_name(s: Shape) -> str:
    return f"{s.d_model}x{s.layers}"

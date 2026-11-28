"""Sample text from a trained checkpoint.

    python scripts/generate.py runs/base --prompt "Once upon a time" --temperature 0.8 --top-p 0.9
"""
import argparse
import json

import torch

from minilm.model import TransformerLM
from minilm.tokenizer import Tokenizer
from minilm.training import load_checkpoint

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("--tok", default="runs/tok")
ap.add_argument("--prompt", default="Once upon a time")
ap.add_argument("--max-tokens", type=int, default=256)
ap.add_argument("--temperature", type=float, default=0.8)
ap.add_argument("--top-p", type=float, default=0.9)
ap.add_argument("--samples", type=int, default=1)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

c = json.load(open(f"{a.run}/config.json"))
model = TransformerLM(c["vocab_size"], c["context_length"], c["d_model"], c["layers"], c["heads"], c["d_ff"], c["rope_theta"])
load_checkpoint(f"{a.run}/model.pt", model)
model.eval()
tok = Tokenizer.from_files(f"{a.tok}/vocab.json", f"{a.tok}/merges.json", ["<|endoftext|>"])
eos = tok.encode("<|endoftext|>")[0]
torch.manual_seed(a.seed)
for i in range(a.samples):
    out = model.generate(torch.tensor(tok.encode(a.prompt)), a.max_tokens, a.temperature, a.top_p, eos)
    print(f"--- sample {i + 1}\n{tok.decode(out.tolist()).replace('<|endoftext|>', '').strip()}\n")

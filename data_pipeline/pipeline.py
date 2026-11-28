"""End-to-end filtering pipeline.

Stage 1 (per document, in parallel worker processes):
    HTML -> text (or WET text as is) -> language ID -> NSFW / toxic classifiers ->
    Gopher rules (and a quality score of the raw text, kept for analysis only).
    Every signal is computed for every English document even if an earlier filter would
    already reject it, so the README can report how filters overlap and the thresholds can
    be changed without re-running the slow part.

Stage 2 (whole corpus, in the parent process), on documents that passed stage 1:
    exact line dedup -> drop documents left with < 50 words -> quality classifier ->
    MinHash/LSH fuzzy dedup -> PII masking (a transformation, not a filter).

The quality classifier runs *after* line dedup on purpose. On raw pages the first 500
words are mostly navigation menus, and the classifier (Wikipedia vs. Common Crawl) scored
the median English page at P(wiki) = 2e-5: it was detecting boilerplate, not content.
Line dedup strips most cross-page boilerplate, and then the scores spread out.

Workers are forked after the fastText models are loaded, so the ~2 GB of classifier
weights are shared copy-on-write instead of being loaded once per process.
"""

from __future__ import annotations

import multiprocessing as mp
from dataclasses import dataclass

import tiktoken

from data_pipeline import classifiers
from data_pipeline.dedup import exact_line_dedup, minhash_dedup
from data_pipeline.extract import extract_text_from_html_bytes
from data_pipeline.gopher import gopher_failures
from data_pipeline.pii import mask_pii


@dataclass
class Thresholds:
    lang_score: float = 0.5     # minimum fastText P(en); 0.65 dropped 8 of 25 hand-labeled English pages
    nsfw: float = 0.5           # remove if P(nsfw) is above this
    toxic: float = 0.5          # remove if P(toxic) is above this
    # minimum P(wiki). The classifier is not calibrated on Common Crawl text (almost every
    # page gets P << 0.5), so it is used as a ranker: 3e-4 is about the median score of
    # line-deduplicated English pages in the WARC sample, i.e. it keeps roughly the better half.
    quality: float = 3e-4
    gopher_full: bool = False   # assignment rules only, or all of Gopher's simple rules
    min_words_after_line_dedup: int = 50
    minhash: tuple = (120, 20, 5, 0.8)  # num_hashes, num_bands, ngram size, Jaccard threshold


_enc = None


def _tokens(text: str) -> int:
    global _enc
    if _enc is None:
        _enc = tiktoken.get_encoding("gpt2")
    return len(_enc.encode_ordinary(text))


def load_models(quality_model: str | None = "quality.bin") -> None:
    """Load the models in this process (call before forking workers)."""
    classifiers._model("lid.176.bin")
    classifiers._model("dolma_jigsaw_nsfw.bin")
    classifiers._model("dolma_jigsaw_hatespeech.bin")
    if quality_model:
        classifiers._model(quality_model)


def score_document(item: tuple, quality_model: str | None = "quality.bin") -> dict:
    """item = (url, payload, charset, is_html). Returns signals; text only for English."""
    url, payload, charset, is_html = item
    text = extract_text_from_html_bytes(payload, charset) if is_html else payload
    rec = {"url": url, "chars": len(text)}
    if not text.strip():
        rec["lang"], rec["lang_score"] = "empty", 0.0
        return rec
    rec["lang"], rec["lang_score"] = classifiers.identify_language(text)
    rec["tokens"] = _tokens(text)
    if rec["lang"] != "en":
        return rec
    rec["text"] = text
    rec["p_nsfw"] = classifiers.prob_of("dolma_jigsaw_nsfw.bin", text, "nsfw")
    rec["p_toxic"] = classifiers.prob_of("dolma_jigsaw_hatespeech.bin", text, "toxic")
    rec["gopher_fails"] = gopher_failures(text, full=False)
    rec["gopher_full_fails"] = gopher_failures(text, full=True)
    rec["p_quality"] = classifiers.quality_score(text, quality_model) if quality_model else None
    return rec


class _Scorer:
    """Picklable callable for Pool.imap (a lambda or closure can't be sent to workers)."""

    def __init__(self, quality_model):
        self.quality_model = quality_model

    def __call__(self, item):
        return score_document(item, self.quality_model)


def score_all(items, workers: int = 6, quality_model: str | None = "quality.bin", chunksize: int = 16):
    """Score an iterable of items in parallel; yields records in input order."""
    load_models(quality_model)
    with mp.get_context("fork").Pool(workers) as pool:
        yield from pool.imap(_Scorer(quality_model), items, chunksize=chunksize)


def stage1_reason(rec: dict, th: Thresholds) -> str | None:
    """The first stage-1 filter (in funnel order) that rejects this record, or None."""
    if rec["lang"] == "empty":
        return "empty"
    if rec["lang"] != "en" or rec["lang_score"] < th.lang_score:
        return "language"
    if rec["p_nsfw"] > th.nsfw or rec["p_toxic"] > th.toxic:
        return "harmful"
    if rec["gopher_full_fails" if th.gopher_full else "gopher_fails"]:
        return "gopher"
    return None


def stage2(docs: list[dict], th: Thresholds, quality_model: str = "quality.bin") -> tuple[list[dict], dict]:
    """Line dedup, short-doc removal, quality filter, fuzzy dedup and PII masking on
    stage-1 survivors."""
    stats = {}
    texts = exact_line_dedup([d["text"] for d in docs])
    nonblank = lambda t: sum(1 for l in t.split("\n") if l.strip())
    lines_before = sum(nonblank(d["text"]) for d in docs)
    lines_after = sum(nonblank(t) for t in texts)
    stats["nonblank_lines_before_line_dedup"], stats["nonblank_lines_after_line_dedup"] = lines_before, lines_after
    after_line = []
    for d, t in zip(docs, texts):
        d = dict(d, text_before_line_dedup=d["text"], text=t)
        if len(t.split()) >= th.min_words_after_line_dedup:
            after_line.append(d)
        else:
            d["removed_by"] = "line_dedup"
    stats["docs_after_line_dedup"] = len(after_line)
    stats["tokens_after_line_dedup"] = sum(_tokens(d["text"]) for d in after_line)

    good = []
    for d in after_line:
        d["p_quality_dedup"] = classifiers.quality_score(d["text"], quality_model)
        if d["p_quality_dedup"] >= th.quality:
            good.append(d)
    stats["docs_after_quality"] = len(good)
    stats["tokens_after_quality"] = sum(_tokens(d["text"]) for d in good)
    qs = sorted(d["p_quality_dedup"] for d in after_line)
    if qs:
        stats["p_quality_after_line_dedup_quantiles"] = {p: qs[int(p * (len(qs) - 1))] for p in (0.1, 0.25, 0.5, 0.75, 0.9)}

    keep, mh = minhash_dedup([d["text"] for d in good], *th.minhash)
    stats["minhash"] = mh
    kept = [good[i] for i in keep]
    pii_totals = {"email": 0, "ip": 0, "phone": 0}
    for d in kept:
        d["text"], counts = mask_pii(d["text"])
        d["pii"] = counts
        for k, v in counts.items():
            pii_totals[k] += v
        d["final_tokens"] = _tokens(d["text"])
    stats["pii_masked"] = pii_totals
    return kept, stats

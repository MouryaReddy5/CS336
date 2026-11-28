"""fastText classifiers: language ID, NSFW, toxic speech, and (trained here) quality.

Model files live in the gitignored ``data/classifiers/``:

* ``lid.176.bin``  - fastText language ID, 176 languages (Joulin et al., 2016), from
  dl.fbaipublicfiles.com
* ``dolma_jigsaw_nsfw.bin`` / ``dolma_jigsaw_hatespeech.bin`` - AI2's Dolma classifiers
  trained on the Jigsaw toxic-comments data (the ones the assignment uses), from the
  ``allenai/dolma-jigsaw-fasttext-bigrams-*`` repositories on Hugging Face
* ``quality.bin`` - trained by ``scripts/data_train_quality.py``

Models are loaded lazily, once per process. fastText predicts on a single line, so
newlines are replaced by spaces first (``predict`` raises on "\\n").
"""

from __future__ import annotations

import os

import fasttext

MODEL_DIR = os.environ.get("CS336_CLASSIFIERS", "data/classifiers")
_models: dict[str, fasttext.FastText._FastText] = {}

# fastText prints a warning to stderr on every load_model; silence it
fasttext.FastText.eprint = lambda *a, **k: None


def _model(name: str):
    if name not in _models:
        _models[name] = fasttext.load_model(os.path.join(MODEL_DIR, name))
    return _models[name]


def predict(model, text: str, k: int = 1) -> list[tuple[str, float]]:
    """[(label without "__label__", probability)], best first.

    Calls the C++ binding directly: fastText 0.9.3's Python ``predict`` uses
    ``np.array(..., copy=False)``, which NumPy 2 rejects."""
    line = text.replace("\n", " ").replace("\r", " ")
    pairs = model.f.predict(line, k, 0.0, "replace")
    return [(label.removeprefix("__label__"), min(float(p), 1.0)) for p, label in pairs]


def identify_language(text: str) -> tuple[str, float]:
    """(ISO code such as "en", confidence in [0, 1])."""
    return predict(_model("lid.176.bin"), text)[0]


def classify_nsfw(text: str) -> tuple[str, float]:
    """("nsfw" | "non-nsfw", confidence)."""
    return predict(_model("dolma_jigsaw_nsfw.bin"), text)[0]


def classify_toxic_speech(text: str) -> tuple[str, float]:
    """("toxic" | "non-toxic", confidence)."""
    return predict(_model("dolma_jigsaw_hatespeech.bin"), text)[0]


def prob_of(model_name: str, text: str, label: str) -> float:
    """Probability of one label, whichever label the model ranks first."""
    for lab, p in predict(_model(model_name), text, k=-1):
        if lab == label:
            return p
    return 0.0


def quality_prep(text: str, max_words: int = 500) -> str:
    """Preprocessing shared by training and inference: whitespace collapsed, first 500
    words, so length and line structure can't serve as shortcuts."""
    return " ".join(text.split()[:max_words])


def quality_score(text: str, model_name: str = "quality.bin") -> float:
    """P(high quality) from the classifier trained on Wikipedia (positive) vs. random
    Common Crawl (negative) text."""
    return prob_of(model_name, quality_prep(text), "wiki")

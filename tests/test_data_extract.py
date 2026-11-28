"""HTML extraction, encoding detection, and (if the model files are present) classifiers."""
import os

import pytest

from data_pipeline.extract import decode_html, extract_text_from_html_bytes

HTML = "<html><head><title>T</title><script>var x=1;</script></head><body><h1>Héllo</h1><p>Wörld café</p></body></html>"


def test_utf8():
    text = extract_text_from_html_bytes(HTML.encode("utf-8"))
    assert "Héllo" in text and "Wörld café" in text and "var x" not in text


def test_declared_latin1():
    raw = HTML.encode("latin-1")
    assert decode_html(raw, "iso-8859-1")[1] == "iso-8859-1"
    assert "Wörld café" in extract_text_from_html_bytes(raw, "iso-8859-1")


def test_detected_encoding_without_declaration():
    raw = ("<html><body><p>" + "Привет, как дела? Это тестовая страница. " * 20 + "</p></body></html>").encode("cp1251")
    text, enc = decode_html(raw)
    assert enc != "utf-8" and "Привет" in text


def test_garbage_never_raises():
    assert isinstance(extract_text_from_html_bytes(b"\xff\xfe\x00<p>\x80\x81</p>"), str)


have_lid = os.path.exists("data/classifiers/lid.176.bin")


@pytest.mark.skipif(not have_lid, reason="data/classifiers/lid.176.bin not downloaded")
def test_language_id():
    from data_pipeline.classifiers import identify_language
    assert identify_language("The weather today is lovely and I am going for a walk in the park.")[0] == "en"
    assert identify_language("今天天气很好，我要去公园散步。")[0] == "zh"
    lang, score = identify_language("Ceci est une phrase en français.\nAvec deux lignes.")
    assert lang == "fr" and 0 < score <= 1

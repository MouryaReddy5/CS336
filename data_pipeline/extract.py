"""HTML -> plain text, and reading WARC / WET files.

Extraction uses Resiliparse (Bevendorff et al.), the library the assignment suggests; it
installs from a prebuilt wheel on macOS arm64. Encoding handling:

1. try strict UTF-8 first: it is by far the most common encoding on the web today, and a
   byte string that decodes as UTF-8 without errors is almost never meant as anything else;
2. otherwise use the charset from the HTTP Content-Type header, if it names a codec
   Python knows;
3. otherwise ask Resiliparse's ``detect_encoding`` (byte-statistics based) to guess;

and decode with ``errors="replace"`` so one bad byte never discards a whole page.
"""

from __future__ import annotations

import codecs
from collections.abc import Iterator
from dataclasses import dataclass

from fastwarc.warc import ArchiveIterator, WarcRecordType
from resiliparse.extract.html2text import extract_plain_text
from resiliparse.parse.encoding import detect_encoding


def decode_html(html_bytes: bytes, declared: str | None = None) -> tuple[str, str]:
    """Return (text, encoding used)."""
    try:
        return html_bytes.decode("utf-8"), "utf-8"
    except UnicodeDecodeError:
        pass
    for enc in (declared, detect_encoding(html_bytes)):
        if not enc:
            continue
        try:
            codecs.lookup(enc)
        except LookupError:
            continue
        return html_bytes.decode(enc, errors="replace"), enc.lower()
    return html_bytes.decode("utf-8", errors="replace"), "utf-8-replace"


def extract_text_from_html_bytes(html_bytes: bytes, declared: str | None = None) -> str:
    """Plain text of all visible content (not only the "main" article), which is the
    closest analogue to what Common Crawl's WET files contain."""
    html, _ = decode_html(html_bytes, declared)
    return extract_plain_text(html)


@dataclass
class Record:
    url: str
    record_id: str
    payload: bytes
    content_type: str = ""
    charset: str | None = None


def iter_warc_html(path: str) -> Iterator[Record]:
    """HTTP responses with an HTML content type from a WARC file."""
    with open(path, "rb") as f:
        for r in ArchiveIterator(f, record_types=WarcRecordType.response, parse_http=True):
            ctype = (r.http_headers.get("Content-Type") or "").split(";")[0].strip().lower()
            if ctype not in ("text/html", "application/xhtml+xml"):
                continue
            yield Record(r.headers.get("WARC-Target-URI"), r.record_id, r.reader.read(), ctype, r.http_charset)


def iter_wet(path: str) -> Iterator[tuple[str, str, str]]:
    """(url, id of the WARC response record it was converted from, text) from a WET file.
    WET payloads are always UTF-8."""
    with open(path, "rb") as f:
        for r in ArchiveIterator(f, record_types=WarcRecordType.conversion):
            text = r.reader.read().decode("utf-8", errors="replace")
            yield r.headers.get("WARC-Target-URI"), r.headers.get("WARC-Refers-To"), text

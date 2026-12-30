"""GOSI's CMS stores rich text pasted from Word: turn it into clean Arabic text.

Tables matter here (contribution rates, benefit scales), so a row becomes one
line with its cells separated by " | " rather than being flattened away.
"""

from __future__ import annotations

import re
import unicodedata
from html import unescape
from html.parser import HTMLParser

_BLOCK = {"p", "div", "br", "li", "ul", "ol", "tr", "table", "h1", "h2", "h3", "h4", "h5", "h6", "section"}
_INVISIBLE = dict.fromkeys([0x200B, 0x200C, 0x200D, 0x200E, 0x200F, 0x202A, 0x202B, 0x202C, 0x202D, 0x202E,
                            0x2066, 0x2067, 0x2068, 0x2069, 0x061C, 0xFEFF, 0x0640, 0x00AD])
_DIGITS = {**{ord("٠") + i: ord("0") + i for i in range(10)}, **{ord("۰") + i: ord("0") + i for i in range(10)}}


def tidy(text: str) -> str:
    """Canonical Arabic: no invisible marks, Western digits, single spaces."""
    text = unicodedata.normalize("NFKC", text).translate(_INVISIBLE).translate(_DIGITS)
    # Persian yeh/keheh pasted into the regulations ("یقصد"); search and TTS want Arabic letters.
    text = text.replace("ی", "ي").replace("ک", "ك").replace("ھ", "ه")
    text = re.sub(r"[ \t\xa0]+", " ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    return re.sub(r"\n{2,}", "\n", text).strip()


class _Text(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self.links: list[tuple[str, str]] = []
        self.skip = 0
        self.cell = 0
        self._href = ""

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag in {"script", "style"}:
            self.skip += 1
        elif tag in {"td", "th"}:
            self.cell += 1
        elif tag in _BLOCK:
            # Inside a cell a paragraph break is just a space: keep the row on one line.
            self.out.append(" " if self.cell and tag != "tr" else "\n")
        if tag == "a" and a.get("href"):
            self.links.append((a["href"].strip(), a.get("title") or ""))

    def handle_endtag(self, tag):
        if tag in {"script", "style"}:
            self.skip = max(0, self.skip - 1)
        elif tag in {"td", "th"}:
            self.cell = max(0, self.cell - 1)
            self.out.append(" | ")
        elif tag in _BLOCK:
            self.out.append(" " if self.cell and tag != "tr" else "\n")

    def handle_data(self, data):
        if not self.skip:
            self.out.append(data.replace("\n", " "))


def parse(html: str | None) -> tuple[str, list[str]]:
    """(clean text, hrefs) for a fragment of CMS HTML."""
    if not html:
        return "", []
    p = _Text()
    p.feed(html if "<" in html else unescape(html))
    p.close()
    text = tidy("".join(p.out))
    text = re.sub(r"(?: \| ?)+(?=\n|$)", "", text)
    return text, [h for h, _ in p.links]


def to_text(html: str | None) -> str:
    return parse(html)[0]

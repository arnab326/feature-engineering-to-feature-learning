"""Checks on README.md: it names only paths that exist, types no result value, and keeps the project's wording rules."""

import re

import pytest

from src import config

README = (config.ROOT / "README.md").read_text(encoding="utf-8")
FENCED = re.compile(r"```.*?```", re.DOTALL)
INLINE = re.compile(r"`[^`\n]*`")
LINK_TARGET = re.compile(r"\]\(([^)\s]+)\)")
PATH = re.compile(r"`((?:src|results|tests|notebooks|web)/[^`*\s]*)`")
BANNED = ["novel research", "state-of-the-art", "state of the art", "breakthrough", "focused on", "paid attention to",
          "understood", "decided because of", "the model thought"]


def _prose() -> str:
    """Return the README with code blocks, inline code and link targets removed."""
    return LINK_TARGET.sub("]", INLINE.sub("", FENCED.sub("", README)))


def test_linked_and_named_paths_exist() -> None:
    """Return nothing; every relative link and every quoted repository path without a wildcard exists."""
    targets = [t for t in LINK_TARGET.findall(README) if not t.startswith("http")]
    named = [p for p in PATH.findall(README) if not p.endswith("/") or (config.ROOT / p).is_dir()]
    missing = [p for p in targets + named if not (config.ROOT / p).exists()]
    assert missing == []


def test_no_decimal_values_in_prose() -> None:
    """Return nothing; no number with a decimal point appears outside code, so no result value is typed in."""
    assert re.findall(r"\d+\.\d+", _prose()) == []


@pytest.mark.parametrize("phrase", BANNED)
def test_banned_phrases_are_absent(phrase: str) -> None:
    """Return nothing; no claim of novelty and none of the rule-10 phrasings, except the required disclaimer."""
    prose = _prose().lower().replace("not novel research", "")
    assert phrase not in prose

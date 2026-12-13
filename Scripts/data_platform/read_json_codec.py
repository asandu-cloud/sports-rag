"""A Match Read's JSON, stored compressed (tracker D149, task 2).

A read's JSON is about 0.85 MB, and ``match_reads`` was 8.2 of the database's 16.3 GB on 12 Dec. zlib takes it to
about a twelfth. A stored value is in one of two forms, and every reader takes both:
- plain JSON text, as every row was stored before this task;
- ``MARK`` followed by the zlib of that exact text, so unpacking gives back the same characters.

Writing the packed form is behind ``SPIX_READ_JSON_STORE=zlib`` (off by default). The release that brings this code
only teaches the readers both forms, and can be reverted at any time. The switch goes on in the window that rewrites
the stored rows (deploy/README.md, section 10).

Anything that reads the column itself, rather than through ``MatchRead`` (whose column type,
``models.json_type.ReadJSON``, uses this module), goes through ``text`` or ``loads``; ``test_read_json_codec`` fails on
a new file that doesn't. Standard library only, so the self-contained tools can use it.
"""
from __future__ import annotations

import json
import os
import zlib
from typing import Any

MARK = b"\x00z"  # JSON text never starts with a NUL byte
LEVEL = 6


def packing() -> bool:
    return os.environ.get("SPIX_READ_JSON_STORE", "").strip().lower() == "zlib"


def pack_text(text: str) -> bytes:
    return MARK + zlib.compress(text.encode("utf-8"), LEVEL)


def is_packed(raw: Any) -> bool:
    return isinstance(raw, (bytes, bytearray, memoryview)) and bytes(raw[:len(MARK)]) == MARK


def text(raw: Any) -> str | None:
    """The stored value as JSON text, whichever form it is in."""
    if raw is None or isinstance(raw, str):
        return raw
    if isinstance(raw, (dict, list)):
        return json.dumps(raw)
    if not isinstance(raw, (bytes, bytearray, memoryview)):
        raise ValueError(f"a read's JSON of type {type(raw).__name__}")
    raw = bytes(raw)
    if raw.startswith(MARK):
        try:
            return zlib.decompress(raw[len(MARK):]).decode("utf-8")
        except zlib.error as error:
            raise ValueError("a packed read's JSON that does not unpack") from error
    if raw[:1] == b"\x00":
        raise ValueError("a read's JSON in an unknown packed form")
    return raw.decode("utf-8")


def loads(raw: Any) -> Any:
    """The stored value as the read itself."""
    if raw is None or isinstance(raw, (dict, list)):
        return raw
    return json.loads(text(raw))

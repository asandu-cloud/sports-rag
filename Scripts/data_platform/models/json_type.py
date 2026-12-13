"""Cross-backend JSON column type.

Uses JSONB on PostgreSQL (indexable, binary-packed). Falls back to the
generic JSON variant for SQLite and other backends so local development
and tests stay portable.
"""

from __future__ import annotations

import json

from sqlalchemy import JSON, Text
from sqlalchemy.dialects.postgresql import JSONB as PG_JSONB
from sqlalchemy.types import TypeDecorator

from .. import read_json_codec

# with_variant lets one column type decl work against every supported
# dialect; tests on sqlite get plain JSON, prod on postgres gets JSONB.
JSONB = JSON().with_variant(PG_JSONB(), "postgresql")


class ReadJSON(TypeDecorator):
    """``match_reads.read_json`` (D149 task 2): plain or packed JSON text on SQLite, JSONB untouched on PostgreSQL.

    Reads take both forms; writes are packed only while ``SPIX_READ_JSON_STORE=zlib`` (see ``read_json_codec``).
    """

    impl = Text
    cache_ok = True

    def load_dialect_impl(self, dialect):
        if dialect.name == "postgresql":
            return dialect.type_descriptor(PG_JSONB())
        return dialect.type_descriptor(Text())

    def process_bind_param(self, value, dialect):
        if value is None or dialect.name == "postgresql":
            return value
        dumped = json.dumps(value)
        return read_json_codec.pack_text(dumped) if read_json_codec.packing() else dumped

    def process_result_value(self, value, dialect):
        if dialect.name == "postgresql":
            return value
        return read_json_codec.loads(value)

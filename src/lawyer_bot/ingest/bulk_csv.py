"""Stream CourtListener's bz2 CSV files without decompressing them to disk.

The files are PostgreSQL `COPY ... CSV` output with `ESCAPE '\\'`: every value is
`"`-quoted, a quote inside a value is `\\"`, a backslash is `\\\\`, and NULL is an
empty unquoted field. Values may contain newlines. Columns are read by header name, so
a new column does not break the build. Rows that cannot be parsed are counted and
skipped; a corrupt bz2 stream (bad block CRC) stops the build.
"""

import bz2
import csv
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

from lawyer_bot.ingest.errors import IngestError

# Opinion text can be several MB. 2**31 - 1 is the largest limit that fits a C long on
# Windows, where sys.maxsize overflows.
FIELD_SIZE_LIMIT = 2**31 - 1
csv.field_size_limit(FIELD_SIZE_LIMIT)


class CourtListenerDialect(csv.Dialect):
    delimiter = ","
    quotechar = '"'
    escapechar = "\\"
    doublequote = False
    skipinitialspace = False
    lineterminator = "\n"
    quoting = csv.QUOTE_MINIMAL
    strict = False


@dataclass
class ReadStats:
    rows: int = 0
    bad_rows: int = 0


def iter_rows(
    path: Path, columns: Sequence[str], stats: ReadStats | None = None
) -> Iterator[dict[str, str]]:
    """Yield each row as a dict of the requested columns (missing values are "")."""
    stats = stats if stats is not None else ReadStats()
    try:
        with bz2.open(path, "rt", encoding="utf-8", errors="replace", newline="") as fh:
            reader = csv.reader(fh, dialect=CourtListenerDialect)
            try:
                header = next(reader)
            except StopIteration:
                return
            except csv.Error as exc:
                raise IngestError(f"{path.name} has an unreadable header") from exc
            index = {name.strip(): i for i, name in enumerate(header)}
            missing = [c for c in columns if c not in index]
            if missing:
                raise IngestError(f"{path.name} has no column(s) {', '.join(missing)}")
            wanted = [(c, index[c]) for c in columns]
            width = len(header)
            while True:
                try:
                    row = next(reader)
                except StopIteration:
                    return
                except csv.Error:
                    stats.bad_rows += 1
                    continue
                if not row:
                    continue
                if len(row) != width:
                    stats.bad_rows += 1
                    continue
                stats.rows += 1
                yield {c: row[i] for c, i in wanted}
    except (OSError, EOFError) as exc:
        raise IngestError(f"{path.name} is not a readable bz2 file: {exc}") from exc


def parse_int(value: str) -> int | None:
    value = value.strip()
    if value.lstrip("-").isdigit():
        return int(value)
    return None


def parse_bool(value: str) -> bool:
    return value.strip().lower() in ("t", "true", "1", "yes")

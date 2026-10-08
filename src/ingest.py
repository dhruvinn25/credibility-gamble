"""Raw CSV -> Parquet, with nothing changed.

Every column is kept as text so that defects in the file (padded strings, sentinel
values, summary lines) are still visible afterwards. Empty cells become nulls.
"""
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

from . import config


def read_header(csv_path: Path) -> list[str]:
    with open(csv_path, "rb") as fh:
        return fh.readline().decode("utf-8").rstrip("\r\n").split(",")


def build_raw_parquet(csv_path: Path | None = None, out_path: Path | None = None, force: bool = False) -> dict:
    """Stream the CSV into an all-text Parquet file. Skipped if the file already exists."""
    csv_path = Path(csv_path or config.raw_csv())
    out_path = Path(out_path or config.RAW_PARQUET)
    info = {"csv": csv_path.name, "csv_bytes": csv_path.stat().st_size}
    if out_path.exists() and not force:
        meta = pq.ParquetFile(out_path).metadata
        return info | {"rows": meta.num_rows, "columns": meta.num_columns, "seconds": None, "rebuilt": False}

    header = read_header(csv_path)
    if len(set(header)) != len(header):
        raise ValueError("duplicate column names in the CSV header")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    reader = pacsv.open_csv(
        csv_path,
        read_options=pacsv.ReadOptions(block_size=64 << 20),
        # the free-text `desc` field contains line breaks inside quotes
        parse_options=pacsv.ParseOptions(newlines_in_values=True),
        convert_options=pacsv.ConvertOptions(
            column_types={name: pa.string() for name in header},
            strings_can_be_null=True,
            null_values=[""],
        ),
    )
    writer, rows = None, 0
    for batch in reader:
        if writer is None:
            writer = pq.ParquetWriter(out_path, batch.schema, compression="zstd")
        writer.write_batch(batch)
        rows += batch.num_rows
    writer.close()
    return info | {"rows": rows, "columns": len(header), "seconds": round(time.perf_counter() - started, 1), "rebuilt": True}


class RawLoans:
    """Column-at-a-time access to the raw Parquet file.

    The all-text table does not fit comfortably in memory, so nothing here ever loads it whole.
    Rows whose `id` is not a number (summary lines, not loans) are filtered out of every read.
    """

    def __init__(self, path: Path | None = None):
        self.path = Path(path or config.RAW_PARQUET)
        self.names = pq.ParquetFile(self.path).schema_arrow.names
        ids = pq.read_table(self.path, columns=["id"]).column("id")
        self.is_loan = pc.utf8_is_digit(ids)
        self.raw_rows = len(ids)
        self.junk_ids = ids.filter(pc.invert(self.is_loan)).to_pylist()
        self.num_rows = self.raw_rows - len(self.junk_ids)

    def unfiltered(self, name: str) -> pa.ChunkedArray:
        return pq.read_table(self.path, columns=[name]).column(name)

    def junk_cells_filled(self) -> int:
        """How many cells outside `id` hold a value in the non-loan rows."""
        not_loan = pc.invert(self.is_loan)
        filled = 0
        for name in self.names:
            if name != "id":
                cells = self.unfiltered(name).filter(not_loan)
                filled += len(cells) - cells.null_count
        return filled

    def col(self, name: str) -> pa.ChunkedArray:
        """One column, loans only, as text."""
        return self.unfiltered(name).filter(self.is_loan)

    def number(self, name: str):
        """One column, loans only, as a float array (missing -> NaN)."""
        return pc.cast(self.col(name), pa.float64()).to_numpy()

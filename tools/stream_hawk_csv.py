# /// script
# requires-python = ">=3.11"
# dependencies = ["boto3", "obstore", "pyarrow", "pyproj", "rich", "shapely>=2"]
# ///
"""First pass: stream a HAWK CSV export to unsorted Parquet parts.

Based on Pete Gadomski's exploration script in cnes-hawk-swot PR #1.
The second pass controls partitions, sort order, file sizes and row groups.

The input is a local path or an object store URL (`s3://bucket/key.csv`),
read as a stream of chunks with obstore. An `AWS_PROFILE` is resolved with
boto3 and passed to obstore; the endpoint comes from `AWS_ENDPOINT_URL`.
An input ending in `.zst` or
`.zstd` is decompressed on the fly. A read cut by a timeout or a dropped
connection resumes where it stopped.

The CSV text is cut at line ends into blocks of about 64 MiB, and each block
is parsed on its own, so memory stays bounded whatever the size of the input.
A line break inside a quoted value is not supported. Production runs should
provide a JSON mapping of every column name to an Arrow type with --schema.
Without it, column types are inferred from the first block; _fuid remains text.

The geometry column is found by name (`geometry` or `wkb_geometry`), read as
hex EWKB, and written as ISO WKB with GeoParquet metadata and the CRS of its
SRID. The output is a directory of Parquet files: rows are buffered until
they take `--part-size-mb` in memory, then written as one file. A CSV without
a geometry column is written as plain Parquet files.

Usage:
    uv run tools/stream_hawk_csv.py <input> <output-dir> --schema types.json
    uv run tools/stream_hawk_csv.py <input> <output-dir> \
      --schema types.json --fuid-prefix 2

The output directory must not exist. Keep it outside the repository, or in
an ignored folder such as data/.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import time
import urllib.parse
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING

import numpy
import pyarrow
import pyarrow.compute
import pyarrow.csv
import pyarrow.parquet

if TYPE_CHECKING:
    from obstore import GetOptions, ObjectMeta
    from obstore.exceptions import GenericError
    from obstore.store import ObjectStore

GEOMETRY_COLUMNS = ("geometry", "wkb_geometry")
GEOMETRY_TYPES = (
    "Point",
    "LineString",
    "LineString",
    "Polygon",
    "MultiPoint",
    "MultiLineString",
    "MultiPolygon",
    "GeometryCollection",
)
ZSTD_SUFFIXES = (".zst", ".zstd")
BLOCK_SIZE = 64 << 20
CHUNK_SIZE = 1 << 20
DEFAULT_PART_SIZE_MB = 512
MAX_RETRIES = 8


def main() -> None:
    """Parse the arguments and run the conversion."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("input", help="CSV file, local path or object store URL")
    parser.add_argument("output", type=Path, help="directory for the Parquet files")
    parser.add_argument("--max-rows", type=int, help="stop after this many rows")
    parser.add_argument(
        "--schema", type=Path, help="JSON mapping of all CSV columns to Arrow types"
    )
    parser.add_argument(
        "--fuid-prefix", help="keep only rows whose _fuid starts with this text"
    )
    parser.add_argument(
        "--part-size-mb",
        type=int,
        default=DEFAULT_PART_SIZE_MB,
        help="in-memory size of the rows of one output file (default: %(default)s)",
    )
    parser.add_argument(
        "--block-size-mb",
        type=int,
        default=BLOCK_SIZE >> 20,
        help="CSV read block size in MiB (default: %(default)s)",
    )
    args = parser.parse_args()
    column_types = load_schema(args.schema) if args.schema else None
    convert(
        args.input,
        args.output,
        args.max_rows,
        args.part_size_mb << 20,
        column_types=column_types,
        fuid_prefix=args.fuid_prefix,
        block_size=args.block_size_mb << 20,
    )


def load_schema(path: Path) -> dict[str, pyarrow.DataType]:
    """Read the column names and Arrow types expected in the CSV header."""
    spec = json.loads(path.read_text())
    if not isinstance(spec, dict) or not spec:
        raise ValueError("Schema must be a non-empty JSON object")
    types = {
        name: pyarrow.type_for_alias(type_name) for name, type_name in spec.items()
    }
    for name in ("_fuid", *GEOMETRY_COLUMNS):
        if name in types and types[name] != pyarrow.string():
            raise ValueError(f"{name} must be string in the CSV schema")
    return types


def convert(
    input: str,
    output: Path,
    max_rows: int | None = None,
    part_size: int = DEFAULT_PART_SIZE_MB << 20,
    *,
    column_types: dict[str, pyarrow.DataType] | None = None,
    fuid_prefix: str | None = None,
    block_size: int = BLOCK_SIZE,
) -> None:
    """Stream the CSV `input` to Parquet files in the new directory `output`.

    Stops after `max_rows` rows if it is not `None`. A new file is started
    when the buffered rows take `part_size` bytes in memory.
    """
    if part_size < 1 or block_size < 1 or (max_rows is not None and max_rows < 1):
        raise ValueError("part_size, block_size and max_rows must be positive")
    if output.exists():
        raise FileExistsError(output)
    from rich.console import Console
    from rich.progress import (
        BarColumn,
        DownloadColumn,
        Progress,
        TextColumn,
        TimeElapsedColumn,
        TransferSpeedColumn,
    )

    console = Console(stderr=True)
    with Progress(
        TextColumn("[bold]{task.description}"),
        BarColumn(),
        DownloadColumn(),
        TransferSpeedColumn(),
        TextColumn("{task.fields[rows]:,} rows"),
        TextColumn("{task.fields[parts]} files"),
        TextColumn("{task.fields[resumes]} resumes"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task(Path(input).name, rows=0, parts=0, resumes=0)

        def on_retry(error: GenericError, offset: int, attempt: int) -> None:
            progress.update(task, resumes=progress.tasks[task].fields["resumes"] + 1)
            if attempt > 1:
                summary = str(error).splitlines()[0]
                console.print(
                    f"Retry {attempt}/{MAX_RETRIES} at byte {offset:,}: {summary}"
                )

        size, chunks = open_chunks(input, on_retry)
        output.mkdir(parents=True)
        writer = PartWriter(output)
        progress.update(task, total=size)
        stream = open_text(input, chunks, lambda n: progress.advance(task, n))
        rows = 0
        for table in read_tables(stream, column_types, block_size=block_size):
            if fuid_prefix is not None:
                table = filter_fuid(table, fuid_prefix)
            if max_rows is not None:
                table = table.slice(0, max_rows - rows)
            if not table.num_rows:
                if max_rows is not None and rows >= max_rows:
                    break
                continue
            writer.add(table, part_size)
            rows += table.num_rows
            progress.update(task, rows=rows, parts=writer.parts)
            if max_rows is not None and rows >= max_rows:
                break
        writer.flush()
        progress.update(task, parts=writer.parts)
    console.print(f"{input} -> {output}: {rows:,} rows in {writer.parts} files")


class PartWriter:
    """Buffer tables and write them as numbered Parquet files in `directory`.

    If the tables have a geometry column, it is decoded from hex EWKB and the
    files have GeoParquet 1.1 metadata written with PyArrow.
    """

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.tables: list[pyarrow.Table] = []
        self.parts = 0
        self.srid: int | None = None
        self.geometry_types: set[str] = set()
        self.bounds: list[float] | None = None

    def add(self, table: pyarrow.Table, part_size: int) -> None:
        """Buffer `table`, and write the buffer once it takes `part_size` bytes."""
        geometry = geometry_column(table.column_names)
        if geometry is not None:
            table = self.decode(table, geometry)
        self.tables.append(table)
        if sum(t.nbytes for t in self.tables) >= part_size:
            self.flush()

    def flush(self) -> None:
        """Write the buffered tables as the next file, if there are any."""
        if not self.tables:
            return
        table = pyarrow.concat_tables(self.tables)
        path = self.directory / f"part-{self.parts:05d}.parquet"
        if "geometry" in table.column_names:
            column = {
                "encoding": "WKB",
                "geometry_types": sorted(self.geometry_types),
            }
            if self.bounds is not None:
                column["bbox"] = self.bounds
            if self.srid is None:
                column["crs"] = None
            elif self.srid != 4326:
                from pyproj import CRS

                column["crs"] = CRS.from_epsg(self.srid).to_json_dict()
            geo = {
                "version": "1.1.0",
                "primary_column": "geometry",
                "columns": {"geometry": column},
            }
            metadata = dict(table.schema.metadata or {})
            metadata[b"geo"] = json.dumps(geo).encode("utf-8")
            table = table.replace_schema_metadata(metadata)
        pyarrow.parquet.write_table(table, path, compression="zstd")
        self.tables = []
        self.geometry_types = set()
        self.bounds = None
        self.parts += 1

    def decode(self, table: pyarrow.Table, geometry: str) -> pyarrow.Table:
        """Replace the hex EWKB column `geometry` with an ISO WKB `geometry` column."""
        import shapely

        geometries = shapely.from_wkb(table[geometry].to_numpy(zero_copy_only=False))
        self.check_srid(geometries)
        present = geometries[~shapely.is_missing(geometries)]
        for type_id, has_z in zip(
            shapely.get_type_id(present), shapely.has_z(present), strict=True
        ):
            name = GEOMETRY_TYPES[int(type_id)]
            self.geometry_types.add(f"{name} Z" if has_z else name)
        bounds = shapely.bounds(present)
        finite = bounds[numpy.isfinite(bounds).all(axis=1)]
        if len(finite):
            current = [
                float(numpy.min(finite[:, 0])),
                float(numpy.min(finite[:, 1])),
                float(numpy.max(finite[:, 2])),
                float(numpy.max(finite[:, 3])),
            ]
            if self.bounds is None:
                self.bounds = current
            else:
                self.bounds = [
                    min(self.bounds[0], current[0]),
                    min(self.bounds[1], current[1]),
                    max(self.bounds[2], current[2]),
                    max(self.bounds[3], current[3]),
                ]
        wkb = shapely.to_wkb(geometries, flavor="iso", include_srid=False)
        return table.drop_columns([geometry]).append_column(
            "geometry", pyarrow.array(wkb, type=pyarrow.binary())
        )

    def check_srid(self, geometries: numpy.ndarray) -> None:
        """Record the SRID of `geometries`, and fail if it is not the only one seen."""
        import shapely

        present = geometries[~shapely.is_missing(geometries)]
        srids = set(numpy.unique(shapely.get_srid(present)).tolist()) - {0}
        if self.srid is not None:
            srids.add(self.srid)
        if len(srids) > 1:
            raise ValueError(f"More than one SRID in the geometries: {sorted(srids)}")
        self.srid = next(iter(srids), None)


class ChunkStream(io.RawIOBase):
    """A readable file over an iterator of byte chunks.

    `on_chunk` is called with the size of each chunk when it is taken.
    """

    def __init__(self, chunks: Iterator, on_chunk: Callable[[int], object]) -> None:
        self.chunks = chunks
        self.on_chunk = on_chunk
        self.view = memoryview(b"")

    def readable(self) -> bool:
        """Return `True`: the stream is readable."""
        return True

    def readinto(self, buffer) -> int:
        """Copy the next bytes into `buffer` and return their count, 0 at the end."""
        while not self.view:
            chunk = next(self.chunks, None)
            if chunk is None:
                return 0
            self.view = memoryview(chunk)
            self.on_chunk(len(self.view))
        n = min(len(buffer), len(self.view))
        buffer[:n] = self.view[:n]
        self.view = self.view[n:]
        return n


def open_chunks(
    input: str, on_retry: Callable[[GenericError, int, int], object]
) -> tuple[int, Iterator]:
    """Open `input` with obstore, and return its size and an iterator of its chunks.

    See `resumable_chunks` for `on_retry`.
    """
    import obstore
    import obstore.store

    url = input if "://" in input else Path(input).resolve().as_uri()
    prefix, _, name = url.rpartition("/")
    provider = s3_credential_provider(url)
    kwargs = {"credential_provider": provider} if provider is not None else {}
    store = obstore.store.from_url(prefix, **kwargs)
    path = urllib.parse.unquote(name)
    meta = obstore.head(store, path)
    return meta["size"], resumable_chunks(store, path, meta, on_retry)


def s3_credential_provider(url: str) -> Callable | None:
    """Let boto3 resolve an AWS profile before handing credentials to obstore."""
    profile = os.environ.get("AWS_PROFILE")
    if not url.startswith(("s3://", "s3a://")) or not profile:
        return None
    import boto3

    credentials = boto3.Session(profile_name=profile).get_credentials()
    if credentials is None:
        raise ValueError(f"No credentials found for AWS profile {profile!r}")

    def provide() -> dict:
        frozen = credentials.get_frozen_credentials()
        return {
            "access_key_id": frozen.access_key,
            "secret_access_key": frozen.secret_key,
            "token": frozen.token,
            "expires_at": None,
        }

    return provide


def resumable_chunks(
    store: ObjectStore,
    path: str,
    meta: ObjectMeta,
    on_retry: Callable[[GenericError, int, int], object],
) -> Iterator:
    """Yield the chunks of `path` in `store`, resuming after transient errors.

    The object store client times out a request that has not finished after
    30 seconds, body included, so a large object read slowly fails mid-body.
    After such an error, the read resumes with a range request from the last
    byte received. The object must keep the e-tag of `meta`, so that bytes of
    two versions are never joined.

    `on_retry` is called with the error, the byte offset, and the count of
    errors in a row without a byte received. The read waits before a retry
    that follows another error, and fails after `MAX_RETRIES` in a row.
    """
    import obstore
    from obstore.exceptions import GenericError

    offset = 0
    attempt = 0
    while offset < meta["size"]:
        options: GetOptions = {"range": {"offset": offset}}
        if meta["e_tag"]:
            options["if_match"] = meta["e_tag"]
        try:
            result = obstore.get(store, path, options=options)
            for chunk in result.stream(min_chunk_size=CHUNK_SIZE):
                offset += len(chunk)
                attempt = 0
                yield chunk
        except GenericError as error:
            attempt += 1
            if attempt > MAX_RETRIES:
                raise
            on_retry(error, offset, attempt)
            if attempt > 1:
                time.sleep(min(2**attempt, 60))


def open_text(
    input: str, chunks: Iterator, on_chunk: Callable[[int], object]
) -> pyarrow.NativeFile:
    """Return the CSV text of `chunks`, the content of `input`.

    The content is decompressed with zstd if the name of `input` says so.
    `on_chunk` is called with the size of each chunk read.
    """
    stream = io.BufferedReader(ChunkStream(chunks, on_chunk), buffer_size=CHUNK_SIZE)
    compression = "zstd" if input.endswith(ZSTD_SUFFIXES) else None
    return pyarrow.input_stream(stream, compression=compression)


def read_tables(
    stream: pyarrow.NativeFile,
    column_types: dict[str, pyarrow.DataType] | None = None,
    *,
    block_size: int = BLOCK_SIZE,
) -> Iterator[pyarrow.Table]:
    """Parse the CSV text of `stream` block by block.

    An explicit schema is checked against the CSV header. Otherwise types are
    inferred from the first block, with geometry and _fuid kept as text.
    """
    names = None
    options = None
    pending = b""
    for block in read_blocks(stream, block_size):
        if names is None:
            block = pending + block
            if (
                column_types is None
                and block.count(b"\n") == 1
                and block.endswith(b"\n")
            ):
                pending = block
                continue
            if column_types is None:
                names, options = infer_columns(block)
            else:
                header = block.split(b"\n", 1)[0].decode("utf-8-sig").rstrip("\r")
                names = next(csv.reader([header]))
                if names != list(column_types):
                    raise ValueError(
                        f"CSV header {names!r} does not match schema "
                        f"{list(column_types)!r}"
                    )
                options = convert_options(column_types)
            block = block[block.index(b"\n") + 1 :]
            if not block:
                continue
        yield pyarrow.csv.read_csv(
            pyarrow.BufferReader(block),
            read_options=pyarrow.csv.ReadOptions(
                column_names=names, block_size=len(block) + 1
            ),
            convert_options=options,
        )


def read_blocks(
    stream: pyarrow.NativeFile, block_size: int = BLOCK_SIZE
) -> Iterator[bytes]:
    """Yield the bytes of `stream` in blocks of whole lines near `block_size`."""
    rest = b""
    while data := stream.read(block_size):
        block = rest + data
        end = block.rfind(b"\n") + 1
        rest = block[end:]
        if end:
            yield block[:end]
    if rest:
        yield rest


def infer_columns(block: bytes) -> tuple[list[str], pyarrow.csv.ConvertOptions]:
    """Return the column names of the CSV text `block`, and options for its types."""
    schema = pyarrow.csv.read_csv(
        pyarrow.BufferReader(block),
        read_options=pyarrow.csv.ReadOptions(block_size=len(block) + 1),
        convert_options=convert_options(
            {c: pyarrow.string() for c in (*GEOMETRY_COLUMNS, "_fuid")}
        ),
    ).schema
    column_types = {
        field.name: (
            pyarrow.string() if pyarrow.types.is_null(field.type) else field.type
        )
        for field in schema
    }
    return schema.names, convert_options(column_types)


def convert_options(
    column_types: dict[str, pyarrow.DataType],
) -> pyarrow.csv.ConvertOptions:
    """Return the CSV conversion options with `column_types`; empty values are null."""
    return pyarrow.csv.ConvertOptions(
        column_types=column_types, strings_can_be_null=True
    )


def geometry_column(names: list[str]) -> str | None:
    """Return the name of the geometry column among `names`, if any."""
    return next((name for name in names if name in GEOMETRY_COLUMNS), None)


def filter_fuid(table: pyarrow.Table, prefix: str) -> pyarrow.Table:
    """Keep the requested identifier prefix before decoding heavy geometries."""
    if "_fuid" not in table.column_names:
        raise ValueError("--fuid-prefix requires an _fuid column")
    return table.filter(pyarrow.compute.starts_with(table["_fuid"], prefix))


if __name__ == "__main__":
    main()

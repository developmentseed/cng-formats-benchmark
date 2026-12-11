"""Estimate original CSV bytes for European lake rows from remote byte samples."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
import random

import obstore
import obstore.store

from stream_hawk_csv import s3_credential_provider


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("--population-rows", type=int, required=True)
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--sample-kib", type=int, default=512)
    parser.add_argument("--seed", type=int, default=20261211)
    args = parser.parse_args()

    os.environ["AWS_PROFILE"] = "cnes-scw"
    os.environ["AWS_ENDPOINT_URL"] = "https://s3.fr-par.scw.cloud"
    prefix, _, path = args.source.rpartition("/")
    store = obstore.store.from_url(
        prefix, credential_provider=s3_credential_provider(args.source)
    )
    size = obstore.head(store, path)["size"]
    sample_bytes = args.sample_kib * 1024
    rng = random.Random(args.seed)
    starts = [
        min(size - sample_bytes, int((i + rng.random()) * size / args.samples))
        for i in range(args.samples)
    ]
    head = bytes(obstore.get_range(store, path, start=0, end=4096))
    header = head.split(b"\n", 1)[0]
    names = header.rstrip(b"\r").split(b",")
    first = names[0] == b"_fuid"
    if not first and names[-1] != b"_fuid":
        raise ValueError("_fuid is not at either end of the CSV row")

    def sample(start: int) -> tuple[int, int]:
        data = bytes(
            obstore.get_range(store, path, start=start, end=start + sample_bytes)
        )
        first_newline = data.find(b"\n")
        last_newline = data.rfind(b"\n")
        if first_newline >= last_newline:
            return 0, 0
        rows = raw_bytes = 0
        for line in data[first_newline + 1 : last_newline].split(b"\n"):
            value = line.split(b",", 1)[0] if first else line.rsplit(b",", 1)[-1]
            if value.rstrip(b"\r").strip(b'"').startswith(b"2"):
                rows += 1
                raw_bytes += len(line) + 1
        return rows, raw_bytes

    with ThreadPoolExecutor(max_workers=16) as pool:
        samples = list(pool.map(sample, starts))
    rows = sum(row_count for row_count, _ in samples)
    raw_bytes = sum(byte_count for _, byte_count in samples)
    if not rows:
        raise RuntimeError("No European rows in samples; use more samples")
    mean_bytes = raw_bytes / rows
    estimated = round(mean_bytes * args.population_rows + len(header) + 1)
    print(f"source_bytes={size}")
    print(f"sampled_europe_rows={rows}")
    print(f"sampled_europe_csv_bytes={raw_bytes}")
    print(f"mean_csv_bytes_per_europe_row={mean_bytes:.1f}")
    print(f"estimated_europe_csv_bytes={estimated}")


if __name__ == "__main__":
    main()

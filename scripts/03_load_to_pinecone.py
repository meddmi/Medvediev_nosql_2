"""Load the prepared arXiv subset and its embeddings into a Pinecone index."""

import time
from collections.abc import Iterator
from typing import Any

import numpy as np
import pandas as pd
from pinecone import Index
from tqdm import tqdm

from common import (
    BATCH_SIZE,
    EMBEDDINGS_PATH,
    MAIN_INDEX_NAME,
    PARQUET_PATH,
    VECTOR_DIM,
    ensure_index,
    get_pinecone_client,
    validate_dependencies,
)

# Metadata is limited to 40 KB per vector; the full abstract is kept in the parquet file
# and should be fetched by id after a search.
ABSTRACT_LIMIT = 500
AUTHORS_LIMIT = 200

STATS_TIMEOUT_S = 60


def load_data() -> tuple[pd.DataFrame, np.ndarray]:
    """Read the dataset and embeddings and check they are consistent."""
    df = pd.read_parquet(PARQUET_PATH)
    embeddings = np.load(EMBEDDINGS_PATH)

    if embeddings.ndim != 2 or embeddings.shape[1] != VECTOR_DIM:
        raise ValueError(
            f"Embeddings have shape {embeddings.shape}, expected (N, {VECTOR_DIM})."
        )
    if len(df) != len(embeddings):
        raise ValueError(
            f"Dataframe has {len(df)} rows but there are {len(embeddings)} embeddings."
        )
    return df, embeddings


def _text(value: Any) -> str:
    """Convert a possibly missing value to a string."""
    return "" if pd.isna(value) else str(value)


def iter_batches(df: pd.DataFrame, embeddings: np.ndarray) -> Iterator[list[dict]]:
    """Yield lists of Pinecone vectors, BATCH_SIZE at a time (row i <-> embeddings[i])."""
    for start in range(0, len(df), BATCH_SIZE):
        chunk = df.iloc[start : start + BATCH_SIZE]
        yield [
            {
                "id": f"paper_{start + offset}",
                "values": embeddings[start + offset].tolist(),
                "metadata": {
                    "arxiv_id": _text(row.id),
                    "title": _text(row.title),
                    "abstract": _text(row.abstract)[:ABSTRACT_LIMIT],
                    "authors": _text(row.authors)[:AUTHORS_LIMIT],
                    "year": int(row.year),  # type: ignore[arg-type]
                    "category": _text(row.category),
                },
            }
            for offset, row in enumerate(chunk.itertuples(index=False))
        ]


def upsert_all(index: Index, df: pd.DataFrame, embeddings: np.ndarray) -> None:
    """Upsert all vectors in batches with a progress bar."""
    total_batches = -(-len(df) // BATCH_SIZE)
    for batch in tqdm(
        iter_batches(df, embeddings),
        total=total_batches,
        desc="Upserting batches to Pinecone",
    ):
        index.upsert(vectors=batch)


def wait_for_count(index: Index, expected: int) -> int:
    """Poll index stats until they reflect the upserted vectors (eventually consistent)."""
    deadline = time.monotonic() + STATS_TIMEOUT_S
    count = index.describe_index_stats().total_vector_count
    while count < expected and time.monotonic() < deadline:
        time.sleep(2)
        count = index.describe_index_stats().total_vector_count
    return count


def main() -> None:
    pc = get_pinecone_client()
    validate_dependencies()

    index = ensure_index(pc)
    df, embeddings = load_data()

    upsert_all(index, df, embeddings)
    print("Upserting completed")

    count = wait_for_count(index, expected=len(df))
    print(f"Index {MAIN_INDEX_NAME} now contains {count} vectors.")
    if count < len(df):
        print(f"Warning: expected at least {len(df)}; stats may still be updating.")


if __name__ == "__main__":
    main()

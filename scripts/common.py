"""Shared configuration and helpers for the Pinecone pipeline scripts."""

import math
import os
import time
from collections.abc import Iterable
from itertools import islice
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Index, Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent

MODEL_NAME = "allenai/specter2_base"
PARQUET_PATH = ROOT / "data" / "arxiv_subset.parquet"
EMBEDDINGS_PATH = ROOT / "embeddings" / "embeddings.npy"
MAIN_INDEX_NAME = "arxiv-papers"
VECTOR_DIM = 768
BATCH_SIZE = 100  # vectors per Pinecone upsert request
EMBED_BATCH_SIZE = 64  # texts per model forward pass
PINECONE_CLOUD = "aws"
PINECONE_REGION = "us-east-1"
INDEX_READY_TIMEOUT_S = 120
STATS_TIMEOUT_S = 60


def get_pinecone_client() -> Pinecone:
    """Create and return a Pinecone client using the configured API key."""
    load_dotenv()
    if not os.getenv("PINECONE_API_KEY"):
        raise OSError("PINECONE_API_KEY environment variable not set.")
    return Pinecone(api_key=os.environ["PINECONE_API_KEY"])


def validate_dependencies() -> None:
    """Check that required input files and environment variables are available."""
    if not PARQUET_PATH.exists():
        raise FileNotFoundError(
            f"Input parquet file {PARQUET_PATH} not found.\nRun scripts/01_prepare_data.py first."
        )
    if not EMBEDDINGS_PATH.exists():
        raise FileNotFoundError(
            f"Input embeddings file {EMBEDDINGS_PATH} not found.\nRun scripts/02_embed.py first."
        )


def ensure_index(
    pc: Pinecone,
    name: str = MAIN_INDEX_NAME,
    dimension: int = VECTOR_DIM,
    metric: str = "cosine",
) -> Index:
    """Create the Pinecone index if it does not already exist and connect to it."""
    if name not in pc.list_indexes().names():
        pc.create_index(
            name=name,
            dimension=dimension,
            metric=metric,
            spec=ServerlessSpec(cloud=PINECONE_CLOUD, region=PINECONE_REGION),
        )
        print(f"Created index {name}")
    else:
        print(f"Index {name} already exists")

    deadline = time.monotonic() + INDEX_READY_TIMEOUT_S
    desc = pc.describe_index(name)
    while not desc.status["ready"]:
        if time.monotonic() > deadline:
            raise TimeoutError(f"Index {name} not ready after {INDEX_READY_TIMEOUT_S}s.")
        time.sleep(1)
        desc = pc.describe_index(name)

    if desc.dimension != dimension:
        raise ValueError(
            f"Index {name} has dimension {desc.dimension}, expected {dimension}. "
            "Delete it or use a different INDEX_NAME."
        )
    print(f"Index {name} is ready with dimension {desc.dimension} and metric {desc.metric}")

    return pc.Index(name)


def connect_to_index(pc: Pinecone, name: str = MAIN_INDEX_NAME) -> Index:
    """Connect to an existing Pinecone index, with a hint if it has not been created yet."""
    if name not in pc.list_indexes().names():
        raise ValueError(
            f"Index {name} not found in Pinecone.\nRun scripts/03_load_to_pinecone.py first."
        )
    return pc.Index(name)


def paper_vector_id(position: int) -> str:
    """Return the Pinecone id of the paper stored at this row of the dataset."""
    return f"paper_{position}"


def check_index_matches_dataset(index: Index, df: pd.DataFrame) -> None:
    """Fail early if the index holds other papers than the dataset (the first and last rows).

    This happens after the dataset or embeddings were regenerated without re-running
    scripts/03_load_to_pinecone.py; the vector count alone would still look right.
    """
    positions = [0, len(df) - 1]
    vectors = index.fetch(ids=[paper_vector_id(p) for p in positions]).vectors
    for position in positions:
        vector = vectors.get(paper_vector_id(position))
        found = vector.metadata.get("arxiv_id") if vector else None
        expected = df.iloc[position]["id"]
        if found != expected:
            raise ValueError(
                f"Index does not match the dataset: {paper_vector_id(position)} is {found!r}, "
                f"expected {expected!r}.\nRe-run scripts/03_load_to_pinecone.py."
            )


def upsert_in_batches(
    index: Index,
    vectors: Iterable[dict],
    total: int,
    batch_size: int = BATCH_SIZE,
    desc: str = "Upserting batches to Pinecone",
) -> None:
    """Upsert vectors in batches of batch_size, showing a progress bar.

    vectors may be a lazy iterable; total is the number of vectors it will yield.
    """
    iterator = iter(vectors)
    for _ in tqdm(range(math.ceil(total / batch_size)), desc=desc):
        batch = list(islice(iterator, batch_size))
        if not batch:
            break
        index.upsert(vectors=batch)


def wait_for_count(index: Index, expected: int) -> int:
    """Poll index stats until they reflect the upserted vectors (eventually consistent)."""
    deadline = time.monotonic() + STATS_TIMEOUT_S
    count = index.describe_index_stats().total_vector_count
    while count < expected and time.monotonic() < deadline:
        time.sleep(2)
        count = index.describe_index_stats().total_vector_count
    return count


def report_index_count(index: Index, index_name: str, expected: int) -> int:
    """Wait for the index stats to catch up, print the vector count and warn if it is low."""
    count = wait_for_count(index, expected)
    print(f"Index {index_name} now contains {count} vectors (expected {expected}).")
    if count < expected:
        print(f"Warning: expected at least {expected}; stats may still be updating.")
    return count


def text_value(value: Any) -> str:
    """Convert a possibly missing value to a string."""
    return "" if pd.isna(value) else str(value)


def paper_metadata(row: Any) -> dict:
    """Return the Pinecone metadata shared by all vectors of a paper (a dataframe row tuple)."""
    return {
        "arxiv_id": text_value(row.id),
        "title": text_value(row.title),
        "year": int(row.year),
        "category": text_value(row.category),
    }


def truncate(text: str, limit: int) -> str:
    """Return text limited to the specified number of characters."""
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + "..."


def encode_texts(
    model: SentenceTransformer,
    texts: list[str],
    batch_size: int = EMBED_BATCH_SIZE,
    show_progress_bar: bool = False,
) -> np.ndarray:
    """Encode texts into normalized embeddings of shape (len(texts), dim)."""
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=show_progress_bar,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    return np.asarray(embeddings)


def encode_query(model: SentenceTransformer, query: str) -> np.ndarray:
    """Encode a query into a normalized embedding vector."""
    return encode_texts(model, [query])[0]

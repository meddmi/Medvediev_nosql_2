"""Shared configuration and helpers for the Pinecone pipeline scripts."""

import os
import time
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from pinecone import Index, Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent

MODEL_NAME = "allenai/specter2_base"
PARQUET_PATH = ROOT / "data" / "arxiv_subset.parquet"
EMBEDDINGS_PATH = ROOT / "embeddings" / "embeddings.npy"
MAIN_INDEX_NAME = "arxiv-papers"
VECTOR_DIM = 768
BATCH_SIZE = 100
PINECONE_CLOUD = "aws"
PINECONE_REGION = "us-east-1"
INDEX_READY_TIMEOUT_S = 120

def get_pinecone_client() -> Pinecone:
    """Create and return a Pinecone client using the configured API key."""
    load_dotenv()
    if not os.getenv("PINECONE_API_KEY"):
        raise OSError("PINECONE_API_KEY environment variable not set.")
    return Pinecone(api_key=os.environ["PINECONE_API_KEY"])

def validate_dependencies() -> None:
    """Check that required input files and environment variables are available."""
    if not PARQUET_PATH.exists():
        raise FileNotFoundError(f"Input parquet file {PARQUET_PATH} not found.\nRun scripts/01_prepare_data.py first.")
    if not EMBEDDINGS_PATH.exists():
        raise FileNotFoundError(f"Input embeddings file {EMBEDDINGS_PATH} not found.\nRun scripts/02_embed.py first.")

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
            raise TimeoutError(
                f"Index {name} not ready after {INDEX_READY_TIMEOUT_S}s."
            )
        time.sleep(1)
        desc = pc.describe_index(name)

    if desc.dimension != dimension:
        raise ValueError(
            f"Index {name} has dimension {desc.dimension}, expected {dimension}. "
            "Delete it or use a different INDEX_NAME."
        )
    print(f"Index {name} is ready with dimension {desc.dimension} and metric {desc.metric}")

    return pc.Index(name)

def truncate(text: str, limit: int) -> str:
    """Return text limited to the specified number of characters."""
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + "..."

def encode_query(model: SentenceTransformer, query: str) -> np.ndarray:
    """Encode a query into a normalized embedding vector."""
    vector = model.encode(query, normalize_embeddings=True, convert_to_numpy=True)
    return np.asarray(vector)

"""Load the prepared arXiv subset and its embeddings into a Pinecone index."""

from collections.abc import Iterator

import numpy as np
import pandas as pd
from pinecone import Index

from common import (
    EMBEDDINGS_PATH,
    MAIN_INDEX_NAME,
    PARQUET_PATH,
    VECTOR_DIM,
    ensure_index,
    get_pinecone_client,
    paper_metadata,
    paper_vector_id,
    report_index_count,
    text_value,
    upsert_in_batches,
    validate_dependencies,
)

# Metadata is limited to 40 KB per vector; the full abstract is kept in the parquet file
# and should be fetched by id after a search.
ABSTRACT_LIMIT = 500
AUTHORS_LIMIT = 200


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


def iter_vectors(df: pd.DataFrame, embeddings: np.ndarray) -> Iterator[dict]:
    """Yield one Pinecone vector per paper, lazily (row i <-> embeddings[i])."""
    for position, row in enumerate(df.itertuples(index=False)):
        yield {
            "id": paper_vector_id(position),
            "values": embeddings[position].tolist(),
            "metadata": {
                **paper_metadata(row),
                "abstract": text_value(row.abstract)[:ABSTRACT_LIMIT],
                "authors": text_value(row.authors)[:AUTHORS_LIMIT],
            },
        }


def upsert_all(index: Index, df: pd.DataFrame, embeddings: np.ndarray) -> None:
    """Upsert all vectors in batches with a progress bar."""
    upsert_in_batches(index, iter_vectors(df, embeddings), total=len(df))


def main() -> None:
    pc = get_pinecone_client()
    validate_dependencies()

    index = ensure_index(pc)
    df, embeddings = load_data()

    upsert_all(index, df, embeddings)
    print("Upserting completed")

    report_index_count(index, MAIN_INDEX_NAME, expected=len(df))


if __name__ == "__main__":
    main()

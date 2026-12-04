"""Run semantic search on the Pinecone index and compare it with local similarity metrics."""

from datetime import datetime

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from common import (
    EMBEDDINGS_PATH,
    MAIN_INDEX_NAME,
    MODEL_NAME,
    PARQUET_PATH,
    encode_query,
    get_pinecone_client,
    validate_dependencies,
)
from search_display import (
    match_ids,
    render_filter_comparison,
    render_matches,
    render_metric_agreement,
    render_metric_table,
    summarize_matches,
)

TOP_K = 5

SEMANTIC_QUERY = "teaching machines to recognize objects in pictures"
FILTER_QUERY = "reinforcement learning"
METRIC_QUERY = FILTER_QUERY

RECENT_YEARS = 5
OLD_YEAR_LIMIT = 2015
FILTER_CATEGORY = "cs.LG"

# Random per-vector length range for the "un-normalized" metric comparison.
SCALE_RANGE = (0.5, 2.0)
SCALE_SEED = 42


def search_pinecone(
    index,
    model: SentenceTransformer,
    query: str,
    top_k: int = TOP_K,
    metadata_filter: dict | None = None,
) -> list[dict]:
    """Query the Pinecone index and return the top_k matches, optionally filtered by metadata."""
    vector = encode_query(model, query).tolist()
    response = index.query(
        vector=vector,
        top_k=top_k,
        include_metadata=True,
        filter=metadata_filter,
    )
    return response["matches"]


def compute_metrics(
    embeddings: np.ndarray,
    query_vec: np.ndarray,
    top_k: int = TOP_K,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Score embeddings against the query by cosine, dot product and L2.

    Return the top_k indices and the full score array for each metric.
    """
    dot_scores = embeddings @ query_vec
    norms = np.linalg.norm(embeddings, axis=1) * np.linalg.norm(query_vec)
    cosine_scores = dot_scores / norms
    l2_distances = np.linalg.norm(embeddings - query_vec, axis=1)

    return {
        "Cosine similarity": (np.argsort(cosine_scores)[::-1][:top_k], cosine_scores),
        "Dot product": (np.argsort(dot_scores)[::-1][:top_k], dot_scores),
        "L2 distance": (np.argsort(l2_distances)[:top_k], l2_distances),
    }


def rescale_embeddings(embeddings: np.ndarray) -> np.ndarray:
    """Return a copy of the embeddings with random vector lengths (directions unchanged)."""
    rng = np.random.default_rng(SCALE_SEED)
    scales = rng.uniform(*SCALE_RANGE, size=(len(embeddings), 1)).astype(embeddings.dtype)
    return embeddings * scales


def main() -> None:
    """Run the semantic search, the filtered searches and the local metric comparisons."""
    pc = get_pinecone_client()
    validate_dependencies()
    if MAIN_INDEX_NAME not in pc.list_indexes().names():
        raise ValueError(
            f"Index {MAIN_INDEX_NAME} not found in Pinecone.\n"
            "Run scripts/03_load_to_pinecone.py first."
        )
    index = pc.Index(MAIN_INDEX_NAME)
    model = SentenceTransformer(MODEL_NAME)
    df = pd.read_parquet(PARQUET_PATH)
    embeddings = np.load(EMBEDDINGS_PATH)
    if len(df) != len(embeddings):
        raise ValueError(f"Dataset has {len(df)} rows but {len(embeddings)} embeddings.")

    # pure semantic search.
    matches = search_pinecone(index, model, SEMANTIC_QUERY)
    render_matches(f"Semantic search: '{SEMANTIC_QUERY}'", matches)

    # the same query without a filter and with filters A and B.
    recent_year = datetime.now().year - RECENT_YEARS
    searches = [
        ("Unfiltered", None),
        (
            f"A: year >= {recent_year} & {FILTER_CATEGORY}",
            {"year": {"$gte": recent_year}, "category": {"$eq": FILTER_CATEGORY}},
        ),
        (f"B: year < {OLD_YEAR_LIMIT}", {"year": {"$lt": OLD_YEAR_LIMIT}}),
    ]
    results = {}
    for label, metadata_filter in searches:
        results[label] = search_pinecone(
            index, model, FILTER_QUERY, metadata_filter=metadata_filter
        )
        render_matches(f"'{FILTER_QUERY}' - {label}", results[label])

    baseline_ids = match_ids(results["Unfiltered"])
    summaries = [summarize_matches(label, results[label], baseline_ids) for label, _ in searches]
    render_filter_comparison(summaries, FILTER_QUERY, TOP_K)

    # local metrics on the normalized embeddings, then on rescaled copies.
    query_vec = encode_query(model, METRIC_QUERY)
    metrics = compute_metrics(embeddings, query_vec)
    render_metric_table(
        df, metrics, f"Similarity metrics on the stored embeddings: '{METRIC_QUERY}'"
    )

    render_metric_agreement(
        df,
        metrics,
        "Metric agreement",
        pinecone_ids=baseline_ids,
        norms=np.linalg.norm(embeddings, axis=1),
    )

    scaled = compute_metrics(rescale_embeddings(embeddings), query_vec)
    render_metric_table(
        df,
        scaled,
        f"Same comparison with random vector lengths x{SCALE_RANGE[0]}-{SCALE_RANGE[1]} "
        "(un-normalized)",
    )
    render_metric_agreement(df, scaled, "Metric agreement (un-normalized)")


if __name__ == "__main__":
    main()

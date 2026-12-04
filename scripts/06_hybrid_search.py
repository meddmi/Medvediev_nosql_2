"""Hybrid search: BM25 (keywords) + vector search (Pinecone), fused with Reciprocal Rank Fusion.

BM25 is strong on exact terms, abbreviations and names; vector search handles paraphrases and
synonyms. RRF merges the two ranked lists using only the ranks, so the incompatible scores
(BM25 score vs cosine similarity) never have to be compared.
"""

import re
from collections import defaultdict

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from common import (
    MODEL_NAME,
    PARQUET_PATH,
    check_index_matches_dataset,
    connect_to_index,
    encode_query,
    get_pinecone_client,
    validate_dependencies,
)
from search_display import console, render_ranking, render_table

TOP_K = 5
CANDIDATES = 50  # how deep into each method's ranking the fusion looks
RRF_K = 60  # the constant from the original RRF paper
RRF_K_COMPARE = (1, RRF_K)

QUERIES = [
    ("Exact term", "BERT fine-tuning"),
    ("Author name", "Yann LeCun convolutional networks"),
    ("Paraphrase", "making computers understand human emotions from text"),
]

STOPWORDS = frozenset(
    ["a", "an", "and", "are", "as", "at", "be", "by", 
     "for", "from", "has", "have", "in", "into", "is", 
     "it", "its", "of", "on", "or", "that", "the", "their", 
     "this", "to", "was", "were", "which", "with", "we", 
     "our", "can", "using", "use", "based"]
)


def tokenize(text: str) -> list[str]:
    """Lowercase text and split it into alphanumeric tokens without stopwords."""
    return [token for token in re.findall(r"[a-z0-9]+", text.lower()) if token not in STOPWORDS]


def build_bm25(df: pd.DataFrame) -> BM25Okapi:
    """Build a BM25 index over the title and abstract of every paper."""
    corpus = (df["title"] + " " + df["abstract"]).tolist()
    return BM25Okapi([tokenize(text) for text in corpus])


def search_bm25(bm25: BM25Okapi, df: pd.DataFrame, query: str, top_k: int) -> list[dict]:
    """Return the top_k papers by BM25 score; papers sharing no term with the query are skipped."""
    scores = bm25.get_scores(tokenize(query))
    hits = []
    for position in np.argsort(-scores)[:top_k]:
        if scores[position] <= 0:
            break
        row = df.iloc[position]
        hits.append(
            {
                "id": row["id"],
                "title": row["title"],
                "category": row["category"],
                "year": int(row["year"]),
                "score": float(scores[position]),
            }
        )
    return hits


def search_vector(index, model: SentenceTransformer, query: str, top_k: int) -> list[dict]:
    """Return the top_k papers by cosine similarity from the Pinecone index."""
    response = index.query(
        vector=encode_query(model, query).tolist(), top_k=top_k, include_metadata=True
    )
    return [
        {
            "id": match["metadata"]["arxiv_id"],
            "title": match["metadata"]["title"],
            "category": match["metadata"]["category"],
            "year": int(match["metadata"]["year"]),  # Pinecone returns numbers as floats
            "score": float(match["score"]),
        }
        for match in response["matches"]
    ]


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = RRF_K) -> list[tuple[str, float]]:
    """Fuse ranked lists of document ids with Reciprocal Rank Fusion.

    score(d) = sum over the lists containing d of 1 / (k + rank of d in that list),
    with ranks starting at 1. Returns (id, score) sorted by score; ties go to the document
    that ranks higher in any list. A small k rewards the very top ranks, a large k flattens
    the differences between ranks, so agreement between lists matters more.
    """
    if k < 0:
        raise ValueError(f"k must not be negative, got {k}.")
    scores: dict[str, float] = defaultdict(float)
    best_rank: dict[str, int] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] += 1.0 / (k + rank)
            best_rank[doc_id] = min(best_rank.get(doc_id, rank), rank)
    return sorted(scores.items(), key=lambda item: (-item[1], best_rank[item[0]]))


def search_hybrid(
    bm25_hits: list[dict], vector_hits: list[dict], k: int = RRF_K, top_k: int = TOP_K
) -> list[dict]:
    """Fuse the BM25 and vector rankings; each hit gets its RRF score and its rank in both."""
    ranks = {
        "BM25": {hit["id"]: rank for rank, hit in enumerate(bm25_hits, start=1)},
        "Vector": {hit["id"]: rank for rank, hit in enumerate(vector_hits, start=1)},
    }
    details = {hit["id"]: hit for hit in bm25_hits + vector_hits}
    fused = reciprocal_rank_fusion([ids_of(bm25_hits), ids_of(vector_hits)], k)
    return [
        {
            **details[doc_id],
            "score": score,
            "ranks": {name: ranks[name].get(doc_id) for name in ranks},
        }
        for doc_id, score in fused[:top_k]
    ]


def ids_of(hits: list[dict]) -> list[str]:
    """Return the document ids of hits, in rank order."""
    return [hit["id"] for hit in hits]


def render_k_comparison(query: str, by_k: dict[int, list[dict]]) -> None:
    """Print the hybrid top results for different RRF k values side by side."""
    ks = list(by_k)
    rows = [
        [str(rank)]
        + [f"{by_k[k][rank - 1]['title']}  ({by_k[k][rank - 1]['score']:.4f})" for k in ks]
        for rank in range(1, TOP_K + 1)
        if all(len(by_k[k]) >= rank for k in ks)
    ]
    first, last = ids_of(by_k[ks[0]]), ids_of(by_k[ks[-1]])
    render_table(
        f"Hybrid top-{TOP_K} for different RRF k: '{query}'",
        ["#"] + [f"k={k}" for k in ks],
        rows,
        caption=f"{len(set(first) & set(last))}/{TOP_K} documents in common, same order: "
        f"{'yes' if first == last else 'no'}",
        justify=["right"] + ["left"] * len(ks),
    )


def main() -> None:
    """Run the three demo queries with BM25, vector and hybrid search and compare the results."""
    pc = get_pinecone_client()
    validate_dependencies()
    index = connect_to_index(pc)
    model = SentenceTransformer(MODEL_NAME)
    df = pd.read_parquet(PARQUET_PATH)
    check_index_matches_dataset(index, df)

    bm25 = build_bm25(df)
    console.print(f"BM25 index built over {len(df)} papers (title + abstract).")

    summary = []
    for label, query in QUERIES:
        bm25_hits = search_bm25(bm25, df, query, CANDIDATES)
        vector_hits = search_vector(index, model, query, CANDIDATES)
        bm25_top, vector_top = bm25_hits[:TOP_K], vector_hits[:TOP_K]
        by_k = {k: search_hybrid(bm25_hits, vector_hits, k) for k in RRF_K_COMPARE}
        hybrid = by_k[RRF_K]

        in_top = set(ids_of(bm25_top)) | set(ids_of(vector_top))
        for hit in hybrid:
            hit["highlight"] = hit["id"] not in in_top

        heading = f"{label}: '{query}'"
        render_ranking(f"BM25 top-{TOP_K} - {heading}", bm25_top, "BM25 score", "{:.2f}")
        render_ranking(f"Vector top-{TOP_K} - {heading}", vector_top, "Cosine")
        render_ranking(
            f"Hybrid (RRF, k={RRF_K}) top-{TOP_K} - {heading}",
            hybrid,
            "RRF score",
            "{:.5f}",
            rank_columns=["BM25", "Vector"],
            caption=(
                f"BM25/Vector = rank in each method (– = outside its top-{CANDIDATES}); "
                f"green = in neither method's top-{TOP_K}"
            ),
        )
        render_k_comparison(query, by_k)

        k_low, k_high = (ids_of(by_k[k]) for k in (RRF_K_COMPARE[0], RRF_K_COMPARE[-1]))
        summary.append(
            [
                heading,
                f"{len(set(ids_of(bm25_top)) & set(ids_of(vector_top)))}/{TOP_K}",
                str(sum(hit["highlight"] for hit in hybrid)),
                f"{len(set(k_low) & set(k_high))}/{TOP_K}",
            ]
        )

    render_table(
        "Summary",
        [
            "Query",
            f"BM25 and vector share (top-{TOP_K})",
            "Hybrid docs in neither top-5",
            f"Hybrid k={RRF_K_COMPARE[0]} vs k={RRF_K_COMPARE[-1]}: shared",
        ],
        summary,
    )


if __name__ == "__main__":
    main()

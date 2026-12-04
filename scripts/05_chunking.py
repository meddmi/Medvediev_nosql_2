"""Split the longest abstracts into chunks, index them in Pinecone and search the chunks.

Two chunking strategies are compared, each stored in its own index:
  * fixed-size: a fixed number of words with a small overlap between neighbouring chunks;
  * semantic: whole sentences are joined until a maximum number of words is reached.
"""

import re
from collections.abc import Callable

import pandas as pd
from pinecone import Index, Pinecone
from sentence_transformers import SentenceTransformer

from common import (
    MODEL_NAME,
    PARQUET_PATH,
    encode_query,
    encode_texts,
    ensure_index,
    get_pinecone_client,
    paper_metadata,
    report_index_count,
    upsert_in_batches,
    validate_dependencies,
)
from search_display import render_chunk_matches, render_table

FIXED_INDEX_NAME = "arxiv-chunks-fixed"
SEMANTIC_INDEX_NAME = "arxiv-chunks-semantic"
NUM_LONGEST_PAPERS = 30
FIXED_CHUNK_WORDS = 80
FIXED_OVERLAP_WORDS = 20
SEMANTIC_MAX_WORDS = 80
OVERLAP_SWEEP = (0, 10, 20, 40)
TOP_K = 5

# The queries target topics of the 30 longest abstracts in the current dataset (seed 42):
# evidential reasoning, nurse rostering with genetic algorithms, MHD turbulence.
TEST_QUERIES = [
    "reasoning under uncertainty with belief functions",
    "genetic algorithm for scheduling staff shifts",
    "dissipation in magnetized turbulent plasma",
]

# A sentence ends at . ! ? followed by whitespace and a capital letter, quote or bracket.
# Requiring the capital keeps "e.g. the", "et al. showed" and "Fig. 3" inside one sentence.
SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'(\[])")

Span = tuple[int, int]  # [start, end) positions in the word list of a text
SpanFn = Callable[[str], list[Span]]


def split_sentences(text: str) -> list[str]:
    """Split text into sentences with a simple punctuation-based rule."""
    return [s.strip() for s in SENTENCE_BOUNDARY.split(text.strip()) if s.strip()]


def sentence_spans(text: str) -> list[Span]:
    """Return the word span of every sentence of the text."""
    spans, position = [], 0
    for sentence in split_sentences(text):
        count = len(sentence.split())
        spans.append((position, position + count))
        position += count
    return spans


def fixed_spans(
    text: str,
    chunk_size: int = FIXED_CHUNK_WORDS,
    overlap: int = FIXED_OVERLAP_WORDS,
) -> list[Span]:
    """Return word spans of chunk_size words where neighbours share `overlap` words."""
    if not 0 <= overlap < chunk_size:
        raise ValueError(f"overlap must be in [0, {chunk_size}), got {overlap}.")
    total = len(text.split())
    step = chunk_size - overlap
    spans = []
    for start in range(0, total, step):
        end = min(start + chunk_size, total)
        spans.append((start, end))
        if end == total:
            break
    return spans


def semantic_spans(text: str, max_words: int = SEMANTIC_MAX_WORDS) -> list[Span]:
    """Return word spans made of whole sentences, closed before they exceed max_words.

    A single sentence longer than max_words becomes its own (oversized) chunk.
    """
    spans: list[Span] = []
    chunk_start: int | None = None
    previous_end = 0
    for start, end in sentence_spans(text):
        if chunk_start is None:
            chunk_start = start
        elif end - chunk_start > max_words:
            spans.append((chunk_start, previous_end))
            chunk_start = start
        previous_end = end
    if chunk_start is not None:
        spans.append((chunk_start, previous_end))
    return spans


def join_spans(text: str, spans: list[Span]) -> list[str]:
    """Cut the text into the chunks described by word spans."""
    words = text.split()
    return [" ".join(words[start:end]) for start, end in spans]


def chunk_fixed(
    text: str,
    chunk_size: int = FIXED_CHUNK_WORDS,
    overlap: int = FIXED_OVERLAP_WORDS,
) -> list[str]:
    """Fixed-size chunking: chunk_size words per chunk, `overlap` words shared with the next."""
    return join_spans(text, fixed_spans(text, chunk_size, overlap))


def chunk_semantic(text: str, max_words: int = SEMANTIC_MAX_WORDS) -> list[str]:
    """Semantic chunking: join whole sentences until max_words would be exceeded."""
    return join_spans(text, semantic_spans(text, max_words))


def chunk_stats(texts: list[str], span_fn: SpanFn) -> list[str]:
    """Describe a chunking strategy on the given texts as one row of table cells."""
    chunk_sizes: list[int] = []
    total_words = cut_chunks = sentences = whole_sentences = 0

    for text in texts:
        spans = span_fn(text)
        sentence_list = sentence_spans(text)
        sentence_starts = {start for start, _ in sentence_list}
        sentence_ends = {end for _, end in sentence_list}

        total_words += len(text.split())
        for start, end in spans:
            chunk_sizes.append(end - start)
            if start not in sentence_starts or end not in sentence_ends:
                cut_chunks += 1
        for sentence_start, sentence_end in sentence_list:
            sentences += 1
            if any(s <= sentence_start and sentence_end <= e for s, e in spans):
                whole_sentences += 1

    return [
        str(len(chunk_sizes)),
        f"{sum(chunk_sizes) / len(chunk_sizes):.1f} ({min(chunk_sizes)}–{max(chunk_sizes)})",
        f"{cut_chunks} ({cut_chunks / len(chunk_sizes):.0%})",
        f"{whole_sentences / sentences:.0%}",
        f"{sum(chunk_sizes) / total_words:.2f}x",
    ]


def render_chunk_comparison(texts: list[str]) -> None:
    """Print chunk counts, sizes, cut sentences and text duplication for each setting."""
    rows = []
    for overlap in OVERLAP_SWEEP:
        used = " (used)" if overlap == FIXED_OVERLAP_WORDS else ""
        label = f"Fixed {FIXED_CHUNK_WORDS}/{overlap}{used}"
        rows.append(
            [label, *chunk_stats(texts, lambda t, o=overlap: fixed_spans(t, overlap=o))]
        )
    rows.append([f"Semantic <={SEMANTIC_MAX_WORDS}", *chunk_stats(texts, semantic_spans)])

    render_table(
        f"Chunking of the {len(texts)} longest abstracts",
        [
            "Strategy",
            "Chunks",
            "Words per chunk: avg (min–max)",
            "Chunks cutting a sentence",
            "Sentences kept whole",
            "Words stored / words in text",
        ],
        rows,
        caption=(
            f"Fixed {FIXED_CHUNK_WORDS}/N = {FIXED_CHUNK_WORDS} words per chunk, N shared with the "
            "next chunk. 'Cutting a sentence' = a chunk starts or ends mid-sentence."
        ),
    )


def build_chunk_records(df: pd.DataFrame, strategy: Callable[[str], list[str]]) -> list[dict]:
    """Split every abstract with the strategy and describe each chunk for Pinecone."""
    records = []
    for row in df.itertuples(index=False):
        for chunk_idx, chunk_text in enumerate(strategy(str(row.abstract))):
            records.append(
                {
                    "id": f"{row.id}_c{chunk_idx}",
                    "text": chunk_text,
                    "metadata": {
                        **paper_metadata(row),
                        "text": chunk_text,
                        "chunk_index": chunk_idx,
                    },
                }
            )
    return records


def reset_index(index: Index) -> None:
    """Remove vectors left by earlier runs, so the index holds exactly the current chunks."""
    if index.describe_index_stats().total_vector_count:
        index.delete(delete_all=True)


def index_chunks(
    pc: Pinecone, model: SentenceTransformer, index_name: str, records: list[dict]
) -> None:
    """Embed the chunks with the model and load them into the Pinecone index."""
    index = ensure_index(pc, index_name)
    reset_index(index)

    embeddings = encode_texts(model, [record["text"] for record in records], show_progress_bar=True)
    vectors = [
        {"id": record["id"], "values": embedding.tolist(), "metadata": record["metadata"]}
        for record, embedding in zip(records, embeddings)
    ]
    upsert_in_batches(index, vectors, total=len(vectors), desc=f"Upsert -> {index_name}")
    report_index_count(index, index_name, expected=len(vectors))


def search_chunks(
    index: Index, model: SentenceTransformer, query: str, top_k: int = TOP_K
) -> list[dict]:
    """Return the top_k chunks of the index closest to the query."""
    vector = encode_query(model, query).tolist()
    return index.query(vector=vector, top_k=top_k, include_metadata=True)["matches"]


def main() -> None:
    """Chunk the longest abstracts two ways, index both and compare chunk search results."""
    validate_dependencies()
    pc = get_pinecone_client()
    model = SentenceTransformer(MODEL_NAME)
    df = pd.read_parquet(PARQUET_PATH)

    subset = df.loc[df["abstract"].str.len().nlargest(NUM_LONGEST_PAPERS).index]
    render_chunk_comparison(subset["abstract"].astype(str).tolist())

    fixed_records = build_chunk_records(subset, chunk_fixed)
    semantic_records = build_chunk_records(subset, chunk_semantic)
    print(f"Articles: {len(subset)}")
    print(f"Fixed-size chunks: {len(fixed_records)}")
    print(f"Semantic chunks:   {len(semantic_records)}")

    index_chunks(pc, model, FIXED_INDEX_NAME, fixed_records)
    index_chunks(pc, model, SEMANTIC_INDEX_NAME, semantic_records)

    fixed_index = pc.Index(FIXED_INDEX_NAME)
    semantic_index = pc.Index(SEMANTIC_INDEX_NAME)
    for query in TEST_QUERIES:
        render_chunk_matches(
            f"'{query}' - fixed-size chunks", search_chunks(fixed_index, model, query)
        )
        render_chunk_matches(
            f"'{query}' - semantic chunks", search_chunks(semantic_index, model, query)
        )


if __name__ == "__main__":
    main()

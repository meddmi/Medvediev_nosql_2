"""Generate normalized text embeddings for the prepared arXiv subset."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from common import EMBEDDINGS_PATH, MODEL_NAME, PARQUET_PATH

BATCH_SIZE = 64


def load_dataset(path: Path) -> pd.DataFrame:
    """Read the prepared parquet dataset, exiting with a hint if the file is missing."""
    if not path.exists():
        sys.exit(f"Input file not found: {path}\nRun scripts/01_prepare_data.py first.")
    return pd.read_parquet(path)


def build_texts(df: pd.DataFrame) -> list[str]:
    """Build one "title [SEP] abstract" input string per paper, in dataframe row order."""
    # The " [SEP] " separator is required: the model was trained on this format.
    # Row order is preserved, so embeddings[i] corresponds to df.iloc[i].
    return (
        df["title"].fillna("").astype(str).str.strip()
        + " [SEP] "
        + df["abstract"].fillna("").astype(str).str.strip()
    ).tolist()


def generate_embeddings(
    texts: list[str], model_name: str, batch_size: int
) -> np.ndarray:
    """Encode texts with the given model and return L2-normalized embeddings of shape (N, dim)."""
    model = SentenceTransformer(model_name)
    print(f"Model: {model_name} | device: {model.device}")

    embeddings = np.asarray(
        model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            normalize_embeddings=True,
        )
    )

    return embeddings


def print_summary(embeddings: np.ndarray) -> None:
    """Print the embedding count, dimensionality and the first vector's norm (should be ~1.0)."""
    first_norm = float(np.linalg.norm(embeddings[0]))
    print(f"Texts processed: {len(embeddings)}")
    print(f"Embedding dimensionality: {embeddings.shape[1]}")
    print(f"First embedding norm: {first_norm:.6f}")


def save_embeddings(embeddings: np.ndarray, output_file: Path) -> None:
    """Save embeddings to a .npy file, creating the parent directory if needed."""
    output_file.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_file, embeddings)
    print(f"Saved embeddings to {output_file}")


def main() -> None:
    """Load the dataset, generate embeddings, print a summary and save them to disk."""
    df = load_dataset(PARQUET_PATH)
    texts = build_texts(df)
    embeddings = generate_embeddings(texts, MODEL_NAME, BATCH_SIZE)
    print_summary(embeddings)
    save_embeddings(embeddings, EMBEDDINGS_PATH)


if __name__ == "__main__":
    main()

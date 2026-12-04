"""Prepare a year- and category-balanced arXiv metadata subset and save it as Parquet."""

import json
import os
import random
from collections import defaultdict

import pandas as pd
from tqdm import tqdm

INPUT_FILE = "arxiv-metadata-oai-snapshot.json"
OUTPUT_FILE = "data/arxiv_subset.parquet"
MAX_RECORDS = 10_000
MAX_AUTHORS = 10

# The snapshot is ordered by date, so its first rows all come from one year (2007).
# Instead the whole file is sampled uniformly inside every (year, is_ml) bucket, which keeps
# every year represented and stops ML categories from being drowned out by physics/math.
SEED = 42
PER_BUCKET = 300
ML_CATEGORIES = {"cs.LG", "cs.CV", "cs.AI", "cs.CL", "cs.NE", "stat.ML"}

def extract_year(paper: dict) -> int:
    """
    Take the year from the paper's first version — this is the arXiv publication date.
    update_date is the date of the last update, which can be years later.
    Format of created: "Mon, 2 Apr 2007 19:18:42 GMT"
    """
    try:
        versions = paper.get("versions", [])
        if versions:
            parts = versions[0].get("created", "").split()
            if len(parts) >= 4 and parts[3].isdigit():
                return int(parts[3])
    except (IndexError, ValueError, KeyError):
        pass
    # Fallback: update_date in "YYYY-MM-DD" format
    return int(paper.get("update_date", "2000-01-01")[:4])

def format_authors(paper: dict) -> str:
    """
    authors_parsed is a structured list [["Last name", "First names", "Suffix"]].
    Build a readable string "Last name First names, Last name First names"
    (for example "LeCun Yann, Bengio Yoshua").
    If authors_parsed is missing, use the raw authors string.
    """
    parsed = paper.get("authors_parsed", [])

    if not parsed:
        return paper.get("authors", "").replace("\n", " ")

    parts = []
    for entry in parsed[:MAX_AUTHORS]:
        last = entry[0].strip() if len(entry) > 0 else ""
        first = entry[1].strip() if len(entry) > 1 else ""
        if last:
            parts.append(f"{last} {first}".strip())
    return ", ".join(parts)

def parse_paper(paper: dict) -> dict | None:
    """Extract the fields needed for analysis, or return None if required text is missing."""
    title = paper.get("title", "").strip()
    abstract = paper.get("abstract", "").strip()
    if not title or not abstract:
        return None

    return {
        "id": paper["id"],
        "title": title.replace("\n", " ").strip(),
        "abstract": abstract.replace("\n", " ").strip(),
        "authors": format_authors(paper),
        "year": extract_year(paper),
        "category": primary_category(paper),
    }

def primary_category(paper: dict) -> str:
    """Return the first (primary) category of a paper."""
    return paper.get("categories", "unknown").split()[0]


def sample_records(path: str, limit: int, per_bucket: int, seed: int) -> list[dict]:
    """Stream a JSON-lines file once and return up to limit records sampled across years.

    Reservoir sampling keeps at most per_bucket random papers per (year, is_ml) bucket,
    so memory stays small even for the multi-GB snapshot. The result is shuffled and
    cut to limit, which keeps the year and category mix roughly proportional.
    """
    rng = random.Random(seed)
    buckets: dict[tuple[int, bool], list[dict]] = defaultdict(list)
    seen: dict[tuple[int, bool], int] = defaultdict(int)

    with open(path, "r", encoding="utf-8") as f:
        for line in tqdm(f, desc="Read the dataset"):
            line = line.strip()
            if not line:
                continue
            paper = json.loads(line)
            if not paper.get("title", "").strip() or not paper.get("abstract", "").strip():
                continue

            key = (extract_year(paper), primary_category(paper) in ML_CATEGORIES)
            seen[key] += 1
            bucket = buckets[key]
            if len(bucket) < per_bucket:
                bucket.append(paper)
            else:
                slot = rng.randrange(seen[key])
                if slot < per_bucket:
                    bucket[slot] = paper

    papers = [paper for bucket in buckets.values() for paper in bucket]
    rng.shuffle(papers)
    records = (parse_paper(paper) for paper in papers[:limit])
    return [record for record in records if record]


def main() -> None:
    os.makedirs("data", exist_ok=True)
    records = sample_records(INPUT_FILE, MAX_RECORDS, PER_BUCKET, SEED)
    df = pd.DataFrame(records)

    print(f"Loaded articles:{len(df)}")
    print("Distribution by categories (top-10):")
    print(df["category"].value_counts().head(10))
    print("Distribution by years:")
    print(df["year"].value_counts().sort_index())
    print("Example record:")
    print(df.iloc[0].to_dict())

    df.to_parquet(OUTPUT_FILE, index=False)
    print(f"\nSaved to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()

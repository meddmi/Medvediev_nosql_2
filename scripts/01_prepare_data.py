# scripts/01_prepare_data.py
"""Prepare an arXiv metadata subset and save it as a Parquet file."""

import json
import os

import pandas as pd
from tqdm import tqdm

INPUT_FILE  = "arxiv-metadata-oai-snapshot.json"
OUTPUT_FILE = "data/arxiv_subset.parquet"
MAX_RECORDS = 10_000

os.makedirs("data", exist_ok=True)

def extract_year(paper: dict) -> int:
    """
    Take the year from the paper's first version — this is the arXiv publication date.
    update_date is the date of the last update, which can be years later.
    Format of created: "Mon, 2 Apr 2007 19:18:42 GMT"
    """
    try:
        versions = paper.get("versions", [])
        if versions:
            created = versions[0]["created"]  # "Mon, 2 Apr 2007 19:18:42 GMT"
            # The year is at the 4th position after splitting on whitespace
            return int(created.split()[3])
    except (IndexError, ValueError, KeyError):
        pass
    # Fallback: update_date in "YYYY-MM-DD" format
    return int(paper.get("update_date", "2000-01-01")[:4])

def format_authors(paper: dict) -> str:
    """
    authors_parsed is a structured list [["Last name", "Initials", ""]].
    Build a readable string "Last name I., Last name I."
    If authors_parsed is missing, use the raw authors string.
    """
    parsed = paper.get("authors_parsed", [])
    if parsed:
        parts = []
        for entry in parsed[:10]:  # at most 10 authors
            last  = entry[0].strip() if len(entry) > 0 else ""
            first = entry[1].strip() if len(entry) > 1 else ""
            if last:
                parts.append(f"{last}{first}".strip())
        return ", ".join(parts)
    # Fallback: raw authors string
    return paper.get("authors", "").replace("\\n", " ")

records = []
with open(INPUT_FILE, "r", encoding="utf-8") as f:
    for line in tqdm(f, desc="Read the dataset"):
        if len(records) >= MAX_RECORDS:
            break
        line = line.strip()
        if not line:
            continue
        paper = json.loads(line)

        abstract = paper.get("abstract", "").strip()
        title    = paper.get("title", "").strip()

        # Skip records without an abstract or a title
        if not abstract or not title:
            continue

        # categories may contain several space-separated categories: "cs.LG cs.AI"
        # Take the first one as the primary
        categories_raw = paper.get("categories", "unknown")
        primary_category = categories_raw.split()[0]

        records.append({
            "id":       paper["id"],
            "title":    title.replace("\\n", " ").strip(),
            "abstract": abstract.replace("\\n", " ").strip(),
            "authors":  format_authors(paper),
            "year":     extract_year(paper),
            "category": primary_category,
        })

df = pd.DataFrame(records)
print(f"Loaded articles:{len(df)}")
print("Distribution by categories (top-10):")
print(df["category"].value_counts().head(10))
print("Distribution by years:")
print(df["year"].value_counts().sort_index().tail(10))
print("Example record:")
print(df.iloc[0].to_dict())

df.to_parquet(OUTPUT_FILE, index=False)
print(f"Saved to {OUTPUT_FILE}")

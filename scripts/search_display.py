"""Terminal output (rich tables and panels) for the search and chunking scripts."""

from collections import Counter

import numpy as np
import pandas as pd
from rich import box
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from common import truncate

ABSTRACT_CHARS = 180
TITLE_CHARS = 70

METRIC_DIRECTIONS = {
    "Cosine similarity": "higher = closer",
    "Dot product": "higher = closer",
    "L2 distance": "lower = closer",
}

console = Console()

Metrics = dict[str, tuple[np.ndarray, np.ndarray]]


# ------------------------------------------------------------------------ summaries


def match_ids(matches: list[dict]) -> list[str]:
    """Return the arXiv ids of Pinecone matches, in rank order."""
    return [match["metadata"]["arxiv_id"] for match in matches]


def format_years(years: list[int]) -> str:
    """Format a list of years as a single year or a "min–max" range."""
    if not years:
        return "–"
    low, high = min(years), max(years)
    return str(low) if low == high else f"{low}–{high}"


def summarize_matches(label: str, matches: list[dict], baseline_ids: list[str]) -> dict:
    """Collect the numbers shown in the filter comparison table for one search."""
    metas = [match["metadata"] for match in matches]
    scores = [match["score"] for match in matches]
    categories = Counter(meta["category"] for meta in metas).most_common(3)
    return {
        "label": label,
        "count": len(matches),
        "years": format_years([int(meta["year"]) for meta in metas]),
        "categories": ", ".join(f"{name} ({count})" for name, count in categories) or "–",
        "overlap": len(set(match_ids(matches)) & set(baseline_ids)),
        "best": max(scores, default=None),
        "mean": sum(scores) / len(scores) if scores else None,
    }


def top_ids(df: pd.DataFrame, metrics: Metrics) -> dict[str, list[str]]:
    """Map each metric name to the arXiv ids of its top results."""
    return {name: [df.iloc[i]["id"] for i in indices] for name, (indices, _) in metrics.items()}


def agreement_lines(df: pd.DataFrame, metrics: Metrics) -> list[str]:
    """Describe how much the dot product and L2 top results agree with the cosine ones."""
    ids = top_ids(df, metrics)
    cosine = ids["Cosine similarity"]
    lines = []
    for name in ("Dot product", "L2 distance"):
        other = ids[name]
        same_order = "yes" if cosine == other else "no"
        lines.append(
            f"• {name} vs cosine: {len(set(cosine) & set(other))}/{len(cosine)} papers in "
            f"common, same order: {same_order}"
        )
    return lines


# ---------------------------------------------------------------------- rendering


def render_matches(title: str, matches: list[dict], caption: str | None = None) -> None:
    """Print Pinecone matches as a table: rank, score, title, category, year, abstract."""
    if not matches:
        console.print(Text(f"\n{title}", style="bold cyan"))
        console.print(Text("  Results not found.", style="dim italic"))
        return

    table = Table(
        title=escape(title),
        caption=escape(caption) if caption else None,
        title_style="bold cyan",
        box=box.ROUNDED,
        show_lines=True,
        expand=True,
    )
    table.add_column("#", justify="right", no_wrap=True)
    table.add_column("Score", justify="right", no_wrap=True)
    table.add_column("Title", ratio=2, overflow="fold")
    table.add_column("Category", no_wrap=True)
    table.add_column("Year", justify="right", no_wrap=True)
    table.add_column("Abstract", ratio=3, overflow="fold")

    for rank, match in enumerate(matches, start=1):
        meta = match["metadata"]
        table.add_row(
            str(rank),
            f"{match['score']:.4f}",
            Text(meta["title"], style="bold"),
            meta["category"],
            str(int(meta["year"])),  # Pinecone returns numbers as floats
            Text(truncate(meta.get("abstract", ""), ABSTRACT_CHARS), style="dim"),
        )
    console.print()
    console.print(table)


def render_filter_comparison(summaries: list[dict], query: str, top_k: int) -> None:
    """Print a table comparing the filtered searches with the unfiltered baseline."""
    table = Table(
        title=escape(f"Filter comparison: query '{query}'"),
        title_style="bold cyan",
        box=box.ROUNDED,
        expand=True,
    )
    table.add_column("Search", no_wrap=True)
    table.add_column("Results", justify="right")
    table.add_column("Years", no_wrap=True)
    table.add_column("Top categories")
    table.add_column(f"Also in unfiltered top-{top_k}", justify="right")
    table.add_column("Best score", justify="right")
    table.add_column("Mean score", justify="right")

    for item in summaries:
        best = "–" if item["best"] is None else f"{item['best']:.4f}"
        mean = "–" if item["mean"] is None else f"{item['mean']:.4f}"
        table.add_row(
            Text(item["label"]),
            str(item["count"]),
            item["years"],
            item["categories"],
            f"{item['overlap']}/{item['count']}" if item["count"] else "–",
            best,
            mean,
        )
    console.print()
    console.print(table)


def render_metric_table(df: pd.DataFrame, metrics: Metrics, title: str) -> None:
    """Print the top results of every metric side by side.

    Green = the paper is in the top results of all metrics, yellow = only in some of them.
    """
    ids = top_ids(df, metrics)
    in_all = set.intersection(*(set(values) for values in ids.values()))

    table = Table(
        title=escape(title), title_style="bold cyan", box=box.ROUNDED, show_lines=True, expand=True
    )
    table.add_column("#", justify="right", no_wrap=True)
    for name in metrics:
        header = Text.assemble((name, "bold"), "\n", (METRIC_DIRECTIONS[name], "dim"))
        table.add_column(header, ratio=1, overflow="fold")

    top_k = len(next(iter(metrics.values()))[0])
    for rank in range(top_k):
        cells = []
        for indices, scores in metrics.values():
            idx = indices[rank]
            row = df.iloc[idx]
            color = "green" if row["id"] in in_all else "yellow"
            cells.append(
                Text.assemble(
                    (truncate(row["title"], TITLE_CHARS), color),
                    "\n",
                    (f"{scores[idx]:.4f} · {row['category']}, {row['year']}", "dim"),
                )
            )
        table.add_row(str(rank + 1), *cells)
    console.print()
    console.print(table)


def render_metric_agreement(
    df: pd.DataFrame,
    metrics: Metrics,
    title: str,
    pinecone_ids: list[str] | None = None,
    norms: np.ndarray | None = None,
) -> None:
    """Print a panel with the overlap between metrics and, optionally, with Pinecone.

    pinecone_ids are the arXiv ids of the unfiltered Pinecone top results for the same query;
    norms are the lengths of the stored embeddings.
    """
    lines = [Text(line) for line in agreement_lines(df, metrics)]

    if pinecone_ids is not None:
        cosine = top_ids(df, metrics)["Cosine similarity"]
        common = len(set(cosine) & set(pinecone_ids))
        full_match = common == len(cosine)
        hint = "" if full_match else " - index may be out of date, re-run 03_load_to_pinecone.py"
        lines.append(
            Text.assemble(
                "• Local cosine vs Pinecone (cosine index): ",
                (f"{common}/{len(cosine)}", "green" if full_match else "yellow"),
                " papers in common",
                hint,
            )
        )
    if norms is not None:
        lines.append(Text(f"• Embedding norms: min {norms.min():.4f}, max {norms.max():.4f}"))

    console.print(Panel(Text("\n").join(lines), title=title, border_style="blue"))


def render_table(
    title: str,
    columns: list[str],
    rows: list[list[str]],
    caption: str | None = None,
    justify: list[str] | None = None,
) -> None:
    """Print rows of text as a table.

    justify gives "left"/"right" per column; by default the first column is left-aligned
    and the rest are right-aligned.
    """
    table = Table(
        title=escape(title),
        caption=escape(caption) if caption else None,
        title_style="bold cyan",
        box=box.ROUNDED,
        expand=True,
    )
    for position, name in enumerate(columns):
        align = justify[position] if justify else ("left" if position == 0 else "right")
        table.add_column(name, justify=align, overflow="fold")
    for row in rows:
        table.add_row(*(Text(cell) for cell in row))
    console.print()
    console.print(table)


def render_chunk_matches(title: str, matches: list[dict]) -> None:
    """Print chunk search results: score, article, chunk number and the start of the chunk."""
    if not matches:
        console.print(Text(f"\n{title}", style="bold cyan"))
        console.print(Text("  Results not found.", style="dim italic"))
        return

    table = Table(
        title=escape(title), title_style="bold cyan", box=box.ROUNDED, show_lines=True, expand=True
    )
    table.add_column("#", justify="right", no_wrap=True)
    table.add_column("Score", justify="right", no_wrap=True)
    table.add_column("Article", ratio=2, overflow="fold")
    table.add_column("Chunk", justify="right", no_wrap=True)
    table.add_column("Chunk text", ratio=3, overflow="fold")

    for rank, match in enumerate(matches, start=1):
        meta = match["metadata"]
        article = Text.assemble(
            (meta["title"], "bold"), "\n", (f"{meta['category']}, {int(meta['year'])}", "dim")
        )
        table.add_row(
            str(rank),
            f"{match['score']:.4f}",
            article,
            f"#{int(meta['chunk_index'])}",
            Text(truncate(meta["text"], ABSTRACT_CHARS), style="dim"),
        )
    console.print()
    console.print(table)


def render_ranking(
    title: str,
    hits: list[dict],
    score_header: str,
    score_format: str = "{:.4f}",
    rank_columns: list[str] | None = None,
    caption: str | None = None,
) -> None:
    """Print a ranked list of documents.

    Each hit has id, title, category, year and score. With rank_columns, hit["ranks"] maps each
    column name to the document's rank in that method (None = not in its candidates). Hits with
    hit["highlight"] set are shown in green.
    """
    table = Table(
        title=escape(title),
        caption=escape(caption) if caption else None,
        title_style="bold cyan",
        box=box.ROUNDED,
        show_lines=True,
        expand=True,
    )
    table.add_column("#", justify="right", no_wrap=True)
    table.add_column(score_header, justify="right", no_wrap=True)
    for name in rank_columns or []:
        table.add_column(name, justify="right", no_wrap=True)
    table.add_column("Title", ratio=3, overflow="fold")
    table.add_column("Category", no_wrap=True)
    table.add_column("Year", justify="right", no_wrap=True)

    for rank, hit in enumerate(hits, start=1):
        style = "green" if hit.get("highlight") else ""
        ranks = [
            "–" if hit["ranks"].get(name) is None else str(hit["ranks"][name])
            for name in rank_columns or []
        ]
        table.add_row(
            str(rank),
            score_format.format(hit["score"]),
            *ranks,
            Text(hit["title"], style=f"bold {style}".strip()),
            hit["category"],
            str(hit["year"]),
        )
    console.print()
    console.print(table)

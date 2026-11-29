"""Save results as CSV, a Markdown table (paste into your README), and a chart."""
from __future__ import annotations

import csv
from pathlib import Path

from .runner import Result


def best(results: list[Result]) -> Result:
    """Highest MRR wins; ties broken by hit rate, then speed."""
    return max(results, key=lambda r: (round(r.mrr, 4), round(r.hit_rate, 4), -r.ms_per_query))


def to_markdown(results: list[Result], k: int) -> str:
    ranked = sorted(results, key=lambda r: (-r.mrr, -r.hit_rate, r.ms_per_query))
    lines = [
        f"| Rank | Retriever | Chunk size | Overlap | Hit rate@{k} | MRR@{k} | Recall@{k} | ms/query |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for i, r in enumerate(ranked, start=1):
        lines.append(
            f"| {i} | {r.retriever} | {r.chunk_size} | {r.overlap} | {r.hit_rate:.0%} | "
            f"{r.mrr:.3f} | {r.recall:.0%} | {r.ms_per_query:.2f} |"
        )
    return "\n".join(lines)


def save(results: list[Result], out_dir: str | Path, k: int) -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {"csv": out / "results.csv", "markdown": out / "results.md"}

    with paths["csv"].open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].as_dict()))
        writer.writeheader()
        writer.writerows(r.as_dict() for r in results)

    winner = best(results)
    paths["markdown"].write_text(
        f"# Benchmark results\n\n**Best setup:** {winner.retriever}, chunk size {winner.chunk_size} "
        f"(MRR {winner.mrr:.3f}, hit rate {winner.hit_rate:.0%})\n\n{to_markdown(results, k)}\n"
    )

    chart = _chart(results, out / "mrr_by_setup.png", k)
    if chart:
        paths["chart"] = chart
    return paths


def _chart(results: list[Result], path: Path, k: int) -> Path | None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    sizes = sorted({r.chunk_size for r in results})
    names = list(dict.fromkeys(r.retriever for r in results))
    width = 0.8 / len(names)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, name in enumerate(names):
        vals = [next((r.mrr for r in results if r.retriever == name and r.chunk_size == s), 0) for s in sizes]
        ax.bar([x + i * width for x in range(len(sizes))], vals, width, label=name)
    ax.set_xticks([x + width * (len(names) - 1) / 2 for x in range(len(sizes))], [str(s) for s in sizes])
    ax.set_xlabel("Chunk size (characters)")
    ax.set_ylabel(f"MRR@{k} (higher is better)")
    ax.set_ylim(0, 1)
    ax.set_title("Retrieval quality by setup")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=len(names))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path

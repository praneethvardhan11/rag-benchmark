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


# ---------- answer quality ----------


def _pct(x: float) -> str:
    return "n/a" if x != x else f"{x:.0%}"  # x != x is NaN


def answers_markdown(scores: list, model: str = "") -> str:
    lines = [
        "| Setup | Claims | Evidence found | Verdict accuracy | Accuracy when found | Correct abstention "
        "| Hallucinated verdict | No-info claims answered correctly | Citation precision | Citation recall "
        "| Invalid citations | Format failures |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for s in sorted(scores, key=lambda s: -(s.verdict_accuracy if s.verdict_accuracy == s.verdict_accuracy else -1)):
        lines.append(
            f"| {s.setup} | {s.n} | {_pct(s.evidence_found)} | {_pct(s.verdict_accuracy)} | "
            f"{_pct(s.accuracy_when_found)} | {_pct(s.correct_abstention)} | {_pct(s.hallucinated_verdict)} | "
            f"{_pct(s.nei_correct)} ({s.nei_claims}) | "
            f"{_pct(s.citation_precision)} | {_pct(s.citation_recall)} | {_pct(s.invalid_citations)} | "
            f"{_pct(s.format_failures)} |"
        )
    note = f"\n\nModel: {model}." if model else ""
    excluded = sum(s.mixed_excluded for s in scores)
    if excluded:
        note += f" {excluded} claim-setup pairs had conflicting gold evidence and were left out of verdict accuracy."
    return "\n".join(lines) + note


def save_answers(scores: list, details: list[dict], out_dir: str | Path, model: str = "") -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {"csv": out / "answers.csv", "detail": out / "answers_detail.csv", "markdown": out / "answers.md"}

    with paths["csv"].open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(scores[0].as_dict()))
        writer.writeheader()
        writer.writerows(s.as_dict() for s in scores)
    with paths["detail"].open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(details[0]))
        writer.writeheader()
        writer.writerows(details)
    paths["markdown"].write_text(f"# Answer quality\n\n{answers_markdown(scores, model)}\n", encoding="utf-8")

    chart = _answers_chart(scores, out / "answers_by_setup.png")
    if chart:
        paths["chart"] = chart
    return paths


def _answers_chart(scores: list, path: Path) -> Path | None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    names = [s.setup for s in scores]
    series = [("Evidence found", [s.evidence_found for s in scores]), ("Verdict accuracy", [s.verdict_accuracy for s in scores])]
    width = 0.8 / len(series)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, (label, vals) in enumerate(series):
        ax.bar([x + i * width for x in range(len(names))], [0 if v != v else v for v in vals], width, label=label)
    ax.set_xticks([x + width * (len(series) - 1) / 2 for x in range(len(names))], names)
    ax.set_xlabel("Retrieval setup (retriever/chunk size)")
    ax.set_ylabel("Share of claims (higher is better)")
    ax.set_ylim(0, 1)
    ax.set_title("Does better retrieval give better answers?")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=len(series))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path

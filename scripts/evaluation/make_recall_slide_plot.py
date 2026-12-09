"""Create the presentation-style Recall@1-5 plot from recall_metrics.csv."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--analysis-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    display_names = {
        "PubCaseFinder": "PubCaseFinder",
        "GestaltMatcher": "GestaltMatcher",
        "PhenotypeSearch": "SemanticSearch",
        "ZeroShot": "LLM (GPT-5.4)",
        "Final": "ZebaraSeek",
    }
    # Keep every method visually distinguishable; reserve purple for the final
    # integrated system instead of using black, which is hard to distinguish
    # from text and axes in slide figures.
    colors = ["#377fc4", "#df3d3d", "#9a8065", "#3aaa43", "#9a72c4"]
    rows = list(csv.DictReader((args.analysis_dir / "recall_metrics.csv").open(encoding="utf-8-sig")))
    rows = [row for row in rows if row["stage"] != "Tentative"]
    stages = [row["stage"] for row in rows]
    cases = int(rows[0]["cases"])

    fig, ax = plt.subplots(figsize=(22, 10))
    x = np.arange(1, 6)
    width = 0.14
    for j, row in enumerate(rows):
        values = [int(row[f"exact_or_close_at_{k}"]) / cases for k in range(1, 6)]
        positions = x + (j - (len(rows) - 1) / 2) * width
        label = display_names.get(row["stage"], row["stage"])
        ax.bar(positions, values, width, color=colors[j], label=label)
        for px, value in zip(positions, values):
            ax.text(
                px,
                value + 0.012,
                f"{value * 100:.1f}%",
                ha="center",
                va="bottom",
                fontsize=18,
                fontweight="bold",
                rotation=-90,
            )

    ax.set_xticks(x, [f"Recall@{k}" for k in x], fontsize=18, fontweight="bold")
    ax.set_ylim(0, 1.14)
    ax.set_ylabel("Recall (Exact + Close)", fontsize=19, fontweight="bold")
    ax.set_title("Recall@1–5", fontsize=24, fontweight="bold", pad=22)
    ax.tick_params(axis="y", labelsize=16)
    for tick in ax.get_yticklabels():
        tick.set_fontweight("bold")
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    legend = ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        fontsize=24,
        frameon=False,
        borderaxespad=0,
    )
    for text in legend.get_texts():
        text.set_fontweight("bold")
    fig.tight_layout(rect=[0, 0, 0.78, 1])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=240, bbox_inches="tight")
    plt.close(fig)
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

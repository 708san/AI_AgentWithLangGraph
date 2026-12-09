"""Create the slide-style Recall comparison for ZebraSeek and external baselines."""

from __future__ import annotations

import argparse
import csv
import tempfile
from pathlib import Path


def read_metrics(path: Path) -> dict[str, dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return {row["stage"]: row for row in csv.DictReader(handle)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--zebraseek-metrics", type=Path, required=True)
    parser.add_argument("--external-metrics", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="zebraseek-plot-mpl-", dir="/tmp") as cache:
        import os
        os.environ["MPLCONFIGDIR"] = cache
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np

        zebra = read_metrics(args.zebraseek_metrics)["Final"]
        external = read_metrics(args.external_metrics)
        rows = [
            ("ZebraSeek", zebra, "#9a72c4"),
            ("PhenoDP", external["PhenoDP"], "#377fc4"),
            ("GestaltMML", external["GestaltMML"], "#df3d3d"),
        ]
        cases = int(zebra["cases"])
        fig, ax = plt.subplots(figsize=(22, 10))
        x = np.arange(1, 6)
        width = 0.20
        for j, (label, row, color) in enumerate(rows):
            values = [int(row[f"exact_or_close_at_{k}"]) / cases for k in range(1, 6)]
            positions = x + (j - (len(rows) - 1) / 2) * width
            ax.bar(positions, values, width, color=color, label=label)
            for px, value in zip(positions, values):
                ax.text(
                    px, value + 0.012, f"{value * 100:.1f}%",
                    ha="center", va="bottom", fontsize=18,
                    fontweight="bold", rotation=-90,
                )

        ax.set_xticks(x, [f"Recall@{k}" for k in x], fontsize=18, fontweight="bold")
        ax.set_ylim(0, 1.14)
        ax.set_ylabel("Recall (Exact + Close)", fontsize=19, fontweight="bold")
        ax.set_title("Recall@1–5: ZebraSeek vs PhenoDP and GestaltMML", fontsize=24, fontweight="bold", pad=22)
        ax.tick_params(axis="y", labelsize=16)
        for tick in ax.get_yticklabels():
            tick.set_fontweight("bold")
        ax.grid(axis="y", linestyle=":", alpha=0.6)
        legend = ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=24, frameon=False, borderaxespad=0)
        for text in legend.get_texts():
            text.set_fontweight("bold")
        fig.tight_layout(rect=[0, 0, 0.77, 1])
        args.output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.output, dpi=240, bbox_inches="tight")
        plt.close(fig)
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Offline evaluation and plots for a saved image-case run.

The script reads saved ``relevant_results.json`` files and a metadata TSV. It
does not call model, image, literature, or ontology APIs.

Example::

    .venv/bin/python scripts/evaluation/analyze_image_case_run.py \
      --run-dir testCode/phenopacket_image_case/runs/all_test_new_data_11151606_fixed \
      --metadata Data/NewData/phenopacket_v1.0.27_New/phenopacket_test_metadata_v0.1.27_GM_v1.1.5_with_phenopacket_data.tsv \
      --output-dir local_artifacts/new_data_11151606_fixed_analysis
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import tempfile
import re
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MONDO_TOOLS = PROJECT_ROOT / "local_artifacts/evaluation/validationCode"
if str(MONDO_TOOLS) not in sys.path:
    sys.path.insert(0, str(MONDO_TOOLS))
try:
    from MondoMatcher import MondoOntologyMatcher  # type: ignore
except ModuleNotFoundError:
    class MondoOntologyMatcher:
        """Offline matcher compatible with the historical image-run analysis.

        Historical Close matching meant only a direct parent/child relation or
        a sibling relation under a parent with at most ``child_threshold``
        children.  It did not treat arbitrary ancestor distance as Close.
        """

        def __init__(self, mondo_path: str, child_threshold: int = 50):
            graph = json.loads(Path(mondo_path).read_text(encoding="utf-8"))["graphs"][0]
            self.omim_to_mondo: dict[str, set[str]] = {}
            self.mondo_to_parents: dict[str, set[str]] = {}
            self.parent_to_child_count: dict[str, int] = {}
            for node in graph.get("nodes", []):
                node_id = node.get("id", "")
                for ref in node.get("meta", {}).get("xrefs", []):
                    value = str(ref.get("val", ""))
                    if value.upper().startswith("OMIM:"):
                        self.omim_to_mondo.setdefault(node_id, set()).add(_omim(value) or "")
            for edge in graph.get("edges", []):
                pred = str(edge.get("pred", ""))
                if "is_a" in pred or pred.endswith("subClassOf"):
                    sub, obj = edge.get("sub"), edge.get("obj")
                    if sub and obj:
                        self.mondo_to_parents.setdefault(sub, set()).add(obj)
                        self.parent_to_child_count[obj] = self.parent_to_child_count.get(obj, 0) + 1
            self.child_threshold = child_threshold

        def _mondo_ids(self, omim: str) -> list[str]:
            return [mondo for mondo, omims in self.omim_to_mondo.items() if omim in omims]

        def judge(self, gold: str, candidate: str) -> str:
            if gold == candidate:
                return "MATCH"
            for gold_node in self._mondo_ids(gold):
                for candidate_node in self._mondo_ids(candidate):
                    if gold_node == candidate_node:
                        return "MATCH"
                    gold_parents = self.mondo_to_parents.get(gold_node, set())
                    candidate_parents = self.mondo_to_parents.get(candidate_node, set())
                    if candidate_node in gold_parents or gold_node in candidate_parents:
                        return "CLOSE MATCH"
                    if gold_parents.intersection(candidate_parents):
                        if any(self.parent_to_child_count.get(parent, 0) <= self.child_threshold
                               for parent in gold_parents.intersection(candidate_parents)):
                            return "CLOSE MATCH"
            return "NO MATCH"


TOOLS: tuple[tuple[str, str], ...] = (
    ("PubCaseFinder", "pubCaseFinder"),
    ("GestaltMatcher", "GestaltMatcher"),
    ("PhenotypeSearch", "phenotypeSearchResult"),
    ("ZeroShot", "zeroShotResult"),
    ("Tentative", "tentativeDiagnosis"),
    ("Final", "finalDiagnosis"),
)


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _omim(value: Any) -> str | None:
    if isinstance(value, dict):
        for key in ("OMIM_id", "omim_id", "disease_id", "candidate_id", "id"):
            if key in value:
                result = _omim(value[key])
                if result:
                    return result
        for value2 in value.values():
            result = _omim(value2)
            if result:
                return result
        return None
    text = str(value or "").strip().upper()
    if text.startswith("OMIM:"):
        text = text[5:]
    digits = "".join(character for character in text if character.isdigit())
    return f"OMIM:{digits}" if digits else None


def _items(value: Any) -> list[dict[str, Any]] | None:
    if isinstance(value, dict):
        value = value.get("ans")
    if not isinstance(value, list):
        return None
    return [item for item in value if isinstance(item, dict)]


def _rank(item: dict[str, Any], fallback: int) -> int | None:
    try:
        value = int(item.get("rank") or item.get("best_rank") or fallback)
    except (TypeError, ValueError):
        value = fallback
    return value if value > 0 else None


def _candidate_id(item: dict[str, Any], key: str) -> str | None:
    if key == "phenotypeSearchResult":
        return _omim(item.get("disease_info"))
    return _omim(item)


def _reflection_correctness(item: dict[str, Any]) -> bool | None:
    """Read both legacy ReflectionFormat and v2 ReflectionFormatV2 fields."""
    value = item.get("Correctness", item.get("correctness"))
    if value is True or (isinstance(value, str) and value.strip().casefold() == "true"):
        return True
    if value is False or (isinstance(value, str) and value.strip().casefold() == "false"):
        return False
    return None


def _name_key(value: Any) -> str:
    text = re.sub(r"\(\s*OMIM[^)]*\)", "", str(value or ""), flags=re.I)
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _first_ranks(
    items: list[dict[str, Any]] | None,
    key: str,
    gold: str,
    matcher: MondoOntologyMatcher,
) -> tuple[int | None, int | None]:
    if items is None:
        return None, None
    exact: list[int] = []
    close: list[int] = []
    for index, item in enumerate(items, 1):
        rank = _rank(item, index)
        candidate = _candidate_id(item, key)
        if rank is None or candidate is None:
            continue
        judgment = matcher.judge(gold, candidate)
        if judgment == "MATCH":
            exact.append(rank)
        elif judgment == "CLOSE MATCH":
            close.append(rank)
    return min(exact, default=None), min(close, default=None)


def _metadata(metadata: Path) -> dict[tuple[str, str], dict[str, Any]]:
    result: dict[tuple[str, str], dict[str, Any]] = {}
    with metadata.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            patient = str(row.get("patient_id") or "").strip()
            image = str(row.get("image_id") or "").strip()
            gold = _omim(row.get("pp_omim_full") or row.get("pp_omim") or row.get("correct_omim") or row.get("disease_id"))
            if patient and gold:
                result[(patient, image)] = row | {"gold": gold}
                if not image:
                    result[(patient, "")] = row | {"gold": gold}
    return result


def _case_rows(run_dir: Path, metadata: Path, matcher: MondoOntologyMatcher) -> list[dict[str, Any]]:
    labels = [label for label, _ in TOOLS]
    meta = _metadata(metadata)
    rows: list[dict[str, Any]] = []
    for summary_path in sorted(run_dir.glob("*/execution_summary.json")):
        summary = _read_json(summary_path)
        if summary.get("status") != "completed":
            continue
        patient = str(summary.get("patient_id") or "")
        image = str(summary.get("image_id") or "")
        gold_row = meta.get((patient, image)) or meta.get((patient, ""))
        if not gold_row:
            patient_rows = [value for (pid, _), value in meta.items() if pid == patient]
            gold_row = patient_rows[0] if patient_rows else None
        result_path = summary_path.parent / "results" / "relevant_results.json"
        if not gold_row or not result_path.is_file():
            continue
        payload = _read_json(result_path)
        tool_results = payload.get("tool_results") or {}
        diagnosis = payload.get("diagnosis_results") or {}
        raw = {
            "PubCaseFinder": tool_results.get("pubCaseFinder"),
            "GestaltMatcher": tool_results.get("GestaltMatcher"),
            "PhenotypeSearch": tool_results.get("phenotypeSearchResult"),
            "ZeroShot": tool_results.get("zeroShotResult"),
            "Tentative": diagnosis.get("tentativeDiagnosis"),
            "Final": diagnosis.get("finalDiagnosis"),
        }
        name_to_omim: dict[str, str] = {}
        for label, key in TOOLS:
            for item in _items(raw[label]) or []:
                candidate = _candidate_id(item, key)
                if candidate:
                    for name_key in (item.get("disease_name"), item.get("disease_name_en"), item.get("omim_disease_name_en")):
                        if name_key:
                            name_to_omim[_name_key(name_key)] = candidate
        row: dict[str, Any] = {
            "patient_id": patient,
            "image_id": image,
            "gene": gold_row.get("pp_gene") or gold_row.get("gene") or "",
            "disease": gold_row.get("disease") or gold_row.get("correct_disease") or gold_row.get("pp_disorder") or "",
            "gold": gold_row["gold"],
            "hpo_count": len((payload.get("input") or {}).get("present_hpo_ids") or []),
            "exact": {},
            "close": {},
            "reflection": [],
            "reflection_true_count": 0,
            "reflection_false_count": 0,
            "reflection_other_count": 0,
        }
        for label, key in TOOLS:
            result_key = key
            if label in {"Tentative", "Final"}:
                result_key = key
            items = _items(raw[label])
            row["exact"][label], row["close"][label] = _first_ranks(items, result_key, row["gold"], matcher)
        reflection = _items(diagnosis.get("reflection")) or []
        row["reflection_true_count"] = sum(_reflection_correctness(item) is True for item in reflection)
        row["reflection_false_count"] = sum(_reflection_correctness(item) is False for item in reflection)
        row["reflection_other_count"] = len(reflection) - row["reflection_true_count"] - row["reflection_false_count"]
        for item in reflection:
            candidate = _omim(
                item.get("candidate_id")
                or item.get("OMIM_id")
                or item.get("omim_id")
                or item.get("disease_id")
            )
            if not candidate:
                candidate = name_to_omim.get(_name_key(
                    item.get("disease_name") or item.get("disease_name_en")
                ))
            if candidate and matcher.judge(row["gold"], candidate) == "MATCH":
                row["reflection"].append({
                    "correctness": _reflection_correctness(item),
                    "disease_name": item.get("disease_name") or item.get("disease_name_en", ""),
                    "omim": candidate,
                })
        rows.append(row)
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _apply_rank_csv(rows: list[dict[str, Any]], rank_csv: Path) -> None:
    """Use an archived Mondo rank table when the original matcher is unavailable."""
    aliases = {"Tentative": "TentativeDiagnosis", "Final": "FinalDiagnosis"}
    with rank_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        archived = {str(row["patient_id"]): row for row in csv.DictReader(handle)}
    for row in rows:
        saved = archived.get(row["patient_id"])
        if not saved:
            continue
        for label, _ in TOOLS:
            prefix = aliases.get(label, label)
            try:
                exact = int(float(saved.get(f"{prefix}_Match_rank") or ""))
            except (TypeError, ValueError):
                exact = None
            try:
                close = int(float(saved.get(f"{prefix}_Close_rank") or ""))
            except (TypeError, ValueError):
                close = None
            row["exact"][label] = exact
            row["close"][label] = close if exact is None else None


def _plots(output: Path, rows: list[dict[str, Any]], metrics: list[dict[str, Any]], reflection: list[dict[str, Any]], comparison: list[dict[str, Any]]) -> None:
    with tempfile.TemporaryDirectory(prefix="image-run-mpl-", dir="/tmp") as cache_dir:
        os.environ.setdefault("MPLCONFIGDIR", cache_dir)
        os.environ.setdefault("XDG_CACHE_HOME", cache_dir)
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.patches as patches
        import numpy as np

        labels = [label for label, _ in TOOLS]
        colors = ["#377fc4", "#df3d3d", "#9a8065", "#3aaa43", "#9a72c4", "#222222"]

        # 1. Case-level overview, in the same table + heatmap style as the old plot.
        ordered = sorted(rows, key=lambda r: (-sum(r["exact"][x] is not None for x in labels), int(r["patient_id"])))
        heat = np.zeros((len(ordered), len(labels)))
        for i, row in enumerate(ordered):
            for j, label in enumerate(labels):
                if row["exact"][label] is not None:
                    heat[i, j] = 2
                elif row["close"][label] is not None:
                    heat[i, j] = 1
        fig = plt.figure(figsize=(20, max(10, len(ordered) * 0.23)))
        grid = fig.add_gridspec(1, 2, width_ratios=[2.8, 3.6], wspace=0.02)
        table_ax = fig.add_subplot(grid[0, 0]); heat_ax = fig.add_subplot(grid[0, 1])
        table_ax.axis("off")
        table_data = [[r["patient_id"], r["gene"][:14], r["disease"][:38], str(r["hpo_count"]), f"{sum(r['exact'][x] is not None for x in labels)}/{len(labels)}"] for r in ordered]
        table = table_ax.table(cellText=table_data, loc="center", cellLoc="left", colWidths=[.12,.18,.48,.10,.12], bbox=[0,0,1,1])
        table.auto_set_font_size(False); table.set_fontsize(6)
        for (ri, _), cell in table.get_celld().items():
            if ri % 2 == 1: cell.set_facecolor("#f5f5f5")
        table_ax.text(.05,1.01,"patient",transform=table_ax.transAxes,fontsize=7,fontweight="bold")
        table_ax.text(.18,1.01,"gene",transform=table_ax.transAxes,fontsize=7,fontweight="bold")
        table_ax.text(.36,1.01,"disease",transform=table_ax.transAxes,fontsize=7,fontweight="bold")
        table_ax.text(.84,1.01,"HPO",transform=table_ax.transAxes,fontsize=7,fontweight="bold")
        table_ax.text(.94,1.01,"exact",transform=table_ax.transAxes,fontsize=7,fontweight="bold")
        cmap = matplotlib.colors.ListedColormap(["#d9d9d9", "#f4a261", "#377fc4"])
        heat_ax.imshow(heat, aspect="auto", cmap=cmap, vmin=0, vmax=2)
        heat_ax.set_xticks(range(len(labels)), labels, rotation=35, ha="right")
        heat_ax.set_yticks(range(len(ordered)), [])
        heat_ax.set_title("Correct disease rank (M=exact, C=close-only)")
        heat_ax.set_xlabel("Tool / stage")
        for i, row in enumerate(ordered):
            for j, label in enumerate(labels):
                exact, close = row["exact"][label], row["close"][label]
                text = f"M{exact}" if exact is not None else f"C{close}" if close is not None else "-"
                heat_ax.text(j, i, text, ha="center", va="center", fontsize=5, color="white" if exact is not None else "black")
        heat_ax.legend(handles=[patches.Patch(color="#377fc4", label="Exact disease found"), patches.Patch(color="#f4a261", label="Close disease only"), patches.Patch(color="#d9d9d9", label="No exact/close rank")], loc="upper left", bbox_to_anchor=(1.01,1))
        fig.suptitle("Correct disease rank by tool/stage with Phenopacket context", y=.999, fontweight="bold")
        fig.tight_layout(rect=[0,0,.92,.985])
        fig.savefig(output / "correct_disease_rank_overview_with_context.png", dpi=220, bbox_inches="tight"); plt.close(fig)

        # 2. Recall@1..5.  Show Exact and Close as one combined hit count;
        # the detailed split remains available in recall_metrics.csv.
        stage_labels = [label for label in labels if label != "Tentative"]
        metric_by_label = {item["stage"]: item for item in metrics}
        fig, ax = plt.subplots(figsize=(20, 9)); x = np.arange(1, 6); width = .14
        for j, label in enumerate(stage_labels):
            totals = [
                metric_by_label[label]["exact_or_close"][str(k)] / len(rows)
                for k in x
            ]
            pos = x + (j - (len(stage_labels)-1)/2) * width
            ax.bar(pos, totals, width, color=colors[j], label=label)
            for px, total in zip(pos, totals):
                ax.text(
                    px, total + .012, f"{total*100:.1f}%",
                    ha="center", va="bottom", fontsize=12,
                    fontweight="bold", rotation=90,
                )
        ax.set_xticks(x, [f"Recall@{k}" for k in x], fontsize=14, fontweight="bold")
        ax.set_ylim(0, 1.12)
        ax.set_ylabel("Recall (Exact + Close)", fontsize=15, fontweight="bold")
        ax.set_title("Recall@1–5", fontsize=18, fontweight="bold", pad=18)
        ax.tick_params(axis="y", labelsize=13)
        for tick in ax.get_yticklabels():
            tick.set_fontweight("bold")
        ax.grid(axis="y", linestyle=":", alpha=.6)
        ax.legend(
            loc="upper left", bbox_to_anchor=(1.02, 1.0),
            fontsize=15, frameon=False,
        )
        for legend_text in ax.get_legend().get_texts():
            legend_text.set_fontweight("bold")
        fig.tight_layout(rect=[0, 0, .78, 1])
        fig.savefig(output / "recall_exact_close_stacked.png", dpi=220, bbox_inches="tight"); plt.close(fig)

        # Keep the previous detailed version as a second output: it preserves
        # the Exact/Close split and includes Tentative for diagnostic review.
        fig, ax = plt.subplots(figsize=(15, 8)); x = np.arange(1, 6); width = .12
        for j, label in enumerate(labels):
            exact = [
                sum(r["exact"][label] is not None and r["exact"][label] <= k for r in rows) / len(rows)
                for k in x
            ]
            close = [
                sum(
                    r["exact"][label] is None
                    and r["close"][label] is not None
                    and r["close"][label] <= k
                    for r in rows
                ) / len(rows)
                for k in x
            ]
            pos = x + (j - (len(labels) - 1) / 2) * width
            ax.bar(pos, exact, width, color=colors[j], label=label)
            ax.bar(
                pos, close, width, bottom=exact, color=colors[j],
                alpha=.38, hatch="//", edgecolor="white",
            )
            for px, total in zip(pos, np.array(exact) + np.array(close)):
                ax.text(
                    px, total + .006, f"{total * 100:.1f}%",
                    ha="center", va="bottom", fontsize=7, rotation=90,
                )
        ax.set_xticks(x, [f"Recall@{k}" for k in x])
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Fraction of cases")
        ax.set_title("Recall@1–5: exact disease + close-only disease")
        ax.grid(axis="y", linestyle=":", alpha=.6)
        ax.legend(ncol=3, loc="upper left", bbox_to_anchor=(0, 1.02))
        fig.tight_layout()
        fig.savefig(
            output / "recall_exact_close_stacked_detailed.png",
            dpi=220, bbox_inches="tight",
        )
        plt.close(fig)

        # 3. Reflection T/F for cases where the gold disease was reflected.
        by_disease: dict[str, dict[str, int]] = {}
        for item in reflection:
            disease = item["disease_name"] or item["omim"]
            bucket = by_disease.setdefault(disease, {"True": 0, "False": 0})
            bucket["True" if item["correctness"] else "False"] += 1
        disease_names = sorted(by_disease, key=lambda d: -(by_disease[d]["True"] + by_disease[d]["False"]))
        fig_h = max(5, len(disease_names) * .28)
        fig, ax = plt.subplots(figsize=(13, fig_h)); y = np.arange(len(disease_names))
        true_values = [by_disease[d]["True"] for d in disease_names]; false_values = [by_disease[d]["False"] for d in disease_names]
        ax.barh(y, true_values, color="#377fc4", label="Reflection=True"); ax.barh(y, false_values, left=true_values, color="#e76f51", label="Reflection=False")
        ax.set_yticks(y, disease_names); ax.invert_yaxis(); ax.set_xlabel("Number of cases"); ax.set_title("Gold disease in Reflection: True / False breakdown"); ax.legend(); ax.grid(axis="x", linestyle=":", alpha=.6); fig.tight_layout()
        fig.savefig(output / "reflection_gold_disease_true_false.png", dpi=220, bbox_inches="tight"); plt.close(fig)

        # 4. Rank before/after Reflection: Tentative versus Final.
        if comparison:
            fig, axes = plt.subplots(1, 2, figsize=(15, max(5, len(comparison) * .22)), sharey=True)
            for ax, correctness, color in zip(axes, ("True", "False"), ("#377fc4", "#e76f51")):
                subset = [item for item in comparison if item["correctness"] == correctness and item["tentative_rank"] != "" and item["final_rank"] != ""]
                subset.sort(key=lambda item: (item["tentative_rank"] or 999, item["patient_id"]))
                y = np.arange(len(subset))
                for yi, item in enumerate(subset):
                    ax.plot([item["tentative_rank"], item["final_rank"]], [yi, yi], color="#999999", linewidth=1)
                    ax.scatter(item["tentative_rank"], yi, color="#377fc4", s=28, label="Tentative" if yi == 0 else None, zorder=3)
                    ax.scatter(item["final_rank"], yi, color=color, s=28, label="Final" if yi == 0 else None, zorder=3)
                ax.set_title(f"Reflection={correctness} (n={len(subset)})")
                ax.set_xlabel("Rank of gold disease (lower is better)")
                ax.set_xlim(0, max([item["tentative_rank"] for item in subset] + [item["final_rank"] for item in subset] + [5]) + 1)
                ax.grid(axis="x", linestyle=":", alpha=.6)
                ax.legend(loc="lower right")
                ax.set_yticks(y, [f"{item['patient_id']}  {item['disease_name'][:28]}" for item in subset], fontsize=7)
            fig.suptitle("Gold-disease rank before and after Reflection", fontweight="bold")
            fig.tight_layout()
            fig.savefig(output / "reflection_rank_before_after_true_false.png", dpi=220, bbox_inches="tight")
            plt.close(fig)

            # Compact summary requested for quick inspection.
            categories = ["improved", "worsened", "unchanged", "dropped_by_final"]
            category_labels = ["Rank improved", "Rank worsened", "Unchanged", "Dropped by Final"]
            category_colors = ["#377fc4", "#e76f51", "#9e9e9e", "#7b2cbf"]
            compact = {}
            for correctness in ("True", "False"):
                compact[correctness] = {category: sum(item["correctness"] == correctness and item["rank_outcome"] == category for item in comparison) for category in categories}
            fig, ax = plt.subplots(figsize=(9, 6))
            x = np.arange(2); bottom = np.zeros(2)
            for category, label, color in zip(categories, category_labels, category_colors):
                values = [compact[correctness][category] for correctness in ("True", "False")]
                ax.bar(x, values, bottom=bottom, color=color, label=label)
                for xi, base, value in zip(x, bottom, values):
                    if value:
                        ax.text(xi, base + value / 2, str(value), ha="center", va="center", color="white" if category != "unchanged" else "black", fontweight="bold")
                bottom += np.array(values)
            ax.set_xticks(x, ["Reflection=True", "Reflection=False"])
            ax.set_ylabel("Number of cases")
            ax.set_title("Tentative → Final rank change by Reflection result")
            ax.legend(loc="upper right")
            ax.grid(axis="y", linestyle=":", alpha=.6)
            fig.tight_layout()
            fig.savefig(output / "reflection_rank_change_tf_summary.png", dpi=220, bbox_inches="tight")
            plt.close(fig)

            # 5. Reflection T/F counts per case and distribution of F counts.
            true_counts = [row["reflection_true_count"] for row in rows]
            false_counts = [row["reflection_false_count"] for row in rows]
            max_false = max(false_counts or [0])
            false_distribution = {count: false_counts.count(count) for count in range(max_false + 1)}
            fig, axes = plt.subplots(1, 2, figsize=(14, 5))
            axes[0].bar(["Reflection=True", "Reflection=False"], [sum(true_counts) / len(rows), sum(false_counts) / len(rows)], color=["#377fc4", "#e76f51"])
            axes[0].set_ylabel("Average number of diseases per case")
            axes[0].set_title("Average Reflection True/False diseases")
            axes[0].grid(axis="y", linestyle=":", alpha=.6)
            for x_pos, value in enumerate([sum(true_counts) / len(rows), sum(false_counts) / len(rows)]):
                axes[0].text(x_pos, value, f"{value:.2f}", ha="center", va="bottom", fontweight="bold")
            axes[1].bar(list(false_distribution), list(false_distribution.values()), color="#e76f51")
            axes[1].set_xlabel("Number of Reflection=False diseases in a case")
            axes[1].set_ylabel("Number of cases")
            axes[1].set_title("Distribution of Reflection=False disease counts")
            axes[1].set_xticks(list(false_distribution))
            axes[1].grid(axis="y", linestyle=":", alpha=.6)
            fig.tight_layout()
            fig.savefig(output / "reflection_tf_average_and_false_distribution.png", dpi=220, bbox_inches="tight")
            plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze a saved image-case run without external API calls.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--rank-csv", type=Path, default=None, help="Optional archived exact/close rank table.")
    args = parser.parse_args()
    run_dir = args.run_dir.expanduser().resolve(); metadata = args.metadata.expanduser().resolve(); output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    mondo_path = MONDO_TOOLS / "mondo-base.json"
    if not mondo_path.is_file():
        mondo_path = PROJECT_ROOT / "HPO_analysis/raw__data/mondo.json"
    matcher = MondoOntologyMatcher(str(mondo_path), child_threshold=50)
    rows = _case_rows(run_dir, metadata, matcher)
    if not rows: raise RuntimeError("No completed cases with usable results were found.")
    if args.rank_csv:
        _apply_rank_csv(rows, args.rank_csv.expanduser().resolve())
    labels = [label for label, _ in TOOLS]
    metrics = []
    for label in labels:
        exact = [r["exact"][label] for r in rows]; close = [r["close"][label] for r in rows]
        metrics.append({"stage": label, "cases": len(rows), "exact": {str(k): sum(x is not None and x <= k for x in exact) for k in range(1,6)}, "close_only": {str(k): sum(x is None and c is not None and c <= k for x,c in zip(exact,close)) for k in range(1,6)}, "exact_or_close": {str(k): sum((x is not None and x <= k) or (x is None and c is not None and c <= k) for x,c in zip(exact,close)) for k in range(1,6)}})
    reflection = [item | {"patient_id": row["patient_id"]} for row in rows for item in row["reflection"]]
    comparison = []
    for row in rows:
        for item in row["reflection"]:
            tentative_exact = row["exact"]["Tentative"]
            tentative_close = row["close"]["Tentative"]
            final_exact = row["exact"]["Final"]
            final_close = row["close"]["Final"]
            tentative_rank = tentative_exact if tentative_exact is not None else tentative_close
            final_rank = final_exact if final_exact is not None else final_close
            if tentative_rank is None and final_rank is None:
                outcome = "not_ranked_in_either"
            elif tentative_rank is None:
                outcome = "entered_at_final_only"
            elif final_rank is None:
                outcome = "dropped_by_final"
            elif final_rank < tentative_rank:
                outcome = "improved"
            elif final_rank > tentative_rank:
                outcome = "worsened"
            else:
                outcome = "unchanged"
            comparison.append({
                "patient_id": row["patient_id"],
                "disease_name": item["disease_name"],
                "omim": item["omim"],
                "correctness": "True" if item["correctness"] else "False",
                "tentative_rank": tentative_rank or "",
                "tentative_rank_type": "Exact" if tentative_exact is not None else "Close" if tentative_close is not None else "Not ranked",
                "final_rank": final_rank or "",
                "final_rank_type": "Exact" if final_exact is not None else "Close" if final_close is not None else "Not ranked",
                "rank_change_final_minus_tentative": final_rank - tentative_rank if tentative_rank is not None and final_rank is not None else "",
                "rank_outcome": outcome,
            })
    overview = []
    for row in rows:
        item = {
            "patient_id": row["patient_id"], "image_id": row["image_id"],
            "gene": row["gene"], "disease": row["disease"],
            "gold": row["gold"], "hpo_count": row["hpo_count"],
        }
        for label in labels:
            item[f"{label}_exact"] = row["exact"][label] or ""
            item[f"{label}_close"] = row["close"][label] or ""
        overview.append(item)
    _write_csv(output / "case_rank_overview.csv", overview, list(overview[0]))
    _write_csv(output / "recall_metrics.csv", [{"stage": m["stage"], "cases": m["cases"], **{f"exact_at_{k}": m["exact"][str(k)] for k in range(1,6)}, **{f"close_only_at_{k}": m["close_only"][str(k)] for k in range(1,6)}, **{f"exact_or_close_at_{k}": m["exact_or_close"][str(k)] for k in range(1,6)}} for m in metrics], ["stage", "cases"] + [f"exact_at_{k}" for k in range(1,6)] + [f"close_only_at_{k}" for k in range(1,6)] + [f"exact_or_close_at_{k}" for k in range(1,6)])
    _write_csv(output / "reflection_gold_disease.csv", reflection, ["patient_id", "disease_name", "omim", "correctness"])
    _write_csv(output / "reflection_rank_comparison.csv", comparison, list(comparison[0]) if comparison else ["patient_id", "disease_name", "omim", "correctness", "tentative_rank", "tentative_rank_type", "final_rank", "final_rank_type", "rank_change_final_minus_tentative", "rank_outcome"])
    compact_rows = []
    for correctness in ("True", "False"):
        compact_rows.append({
            "reflection_correctness": correctness,
            "rank_improved": sum(item["correctness"] == correctness and item["rank_outcome"] == "improved" for item in comparison),
            "rank_worsened": sum(item["correctness"] == correctness and item["rank_outcome"] == "worsened" for item in comparison),
            "unchanged": sum(item["correctness"] == correctness and item["rank_outcome"] == "unchanged" for item in comparison),
            "dropped_by_final": sum(item["correctness"] == correctness and item["rank_outcome"] == "dropped_by_final" for item in comparison),
        })
    _write_csv(output / "reflection_rank_change_tf_summary.csv", compact_rows, list(compact_rows[0]))
    per_case_reflection = [
        {
            "patient_id": row["patient_id"],
            "reflection_true_count": row["reflection_true_count"],
            "reflection_false_count": row["reflection_false_count"],
            "reflection_other_count": row["reflection_other_count"],
        }
        for row in rows
    ]
    _write_csv(output / "reflection_tf_counts_by_case.csv", per_case_reflection, list(per_case_reflection[0]))
    false_counts = [row["reflection_false_count"] for row in rows]
    distribution_rows = [{"false_count": count, "case_count": false_counts.count(count)} for count in range(max(false_counts or [0]) + 1)]
    _write_csv(output / "reflection_false_count_distribution.csv", distribution_rows, ["false_count", "case_count"])
    _plots(output, rows, metrics, reflection, comparison)
    summary = {"run_dir": str(run_dir), "metadata": str(metadata), "case_count": len(rows), "metrics": metrics, "reflection_gold_disease_count": len(reflection), "reflection_true_average": sum(row["reflection_true_count"] for row in rows) / len(rows), "reflection_false_average": sum(row["reflection_false_count"] for row in rows) / len(rows), "outputs": [str(p) for p in output.iterdir()]}
    (output / "analysis_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

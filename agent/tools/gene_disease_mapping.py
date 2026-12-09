"""Conservative exact-symbol mapping from genes to locally known OMIM diseases."""

from __future__ import annotations

import csv
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any

from .candidate_metadata import canonical_omim_id, known_disease_name


_ASSOCIATION_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "genes_to_disease_hpo_2026-09-01.tsv"
)


@lru_cache(maxsize=1)
def _unique_mendelian_omim_by_gene() -> dict[str, str]:
    associations: dict[str, set[str]] = defaultdict(set)
    try:
        with _ASSOCIATION_PATH.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                gene = (row.get("gene_symbol") or "").strip().upper()
                disease_id = row.get("disease_id") or ""
                if (
                    gene
                    and row.get("association_type") == "MENDELIAN"
                    and disease_id.startswith("OMIM:")
                ):
                    canonical_id = canonical_omim_id(disease_id)
                    if canonical_id:
                        associations[gene].add(canonical_id)
    except OSError:
        return {}

    # Do not choose among multiple diseases or treat gene-level OMIM records as
    # phenotype diagnoses. Require one curated Mendelian disease and a local
    # disease title before emitting an OMIM identity.
    return {
        gene: next(iter(disease_ids))
        for gene, disease_ids in associations.items()
        if len(disease_ids) == 1 and known_disease_name(next(iter(disease_ids)))
    }


def resolve_gene_to_omim_disease(value: Any) -> tuple[str, str] | None:
    """Resolve a bare exact gene symbol only when its disease link is unique."""
    gene_symbol = str(value or "").strip()
    if not gene_symbol or any(char.isspace() for char in gene_symbol):
        return None
    omim_id = _unique_mendelian_omim_by_gene().get(gene_symbol.upper())
    if not omim_id:
        return None
    disease_name = known_disease_name(omim_id)
    return (omim_id, disease_name) if disease_name else None

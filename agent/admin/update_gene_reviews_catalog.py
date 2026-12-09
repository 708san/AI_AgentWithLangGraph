#!/usr/bin/env python3
"""Explicitly refresh the bundled GeneReviews chapter catalog from NCBI."""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CATALOG = (
    PROJECT_ROOT / "agent" / "data" / "knowledge" / "gene_reviews_catalog.json"
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Fetch the current GeneReviews chapter catalog from NCBI Bookshelf "
            "and atomically replace the local knowledge catalog."
        )
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_CATALOG,
        help=f"Catalog destination (default: {DEFAULT_CATALOG})",
    )
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    # The adapter reads this setting at import time. A failed refresh preserves
    # the previous catalog file.
    os.environ["GENEREVIEWS_CATALOG_CACHE"] = str(output)
    sys.path.insert(0, str(PROJECT_ROOT))
    from agent.tools.disease_information_search import refresh_gene_reviews_catalog

    try:
        records = refresh_gene_reviews_catalog()
    except Exception as exc:
        print(f"Catalog refresh failed; existing catalog was preserved: {exc}", file=sys.stderr)
        return 1

    metadata = {
        "provider": "NCBI Bookshelf GeneReviews",
        "catalog_path": str(output),
        "record_count": len(records),
        "refreshed_at": datetime.now(timezone.utc).isoformat(),
        "refresh_method": "NCBI Books ESearch/ESummary; OAI fallback",
    }
    metadata_path = output.with_suffix(output.suffix + ".metadata.json")
    temporary = metadata_path.with_suffix(metadata_path.suffix + ".tmp")
    try:
        temporary.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        temporary.replace(metadata_path)
    except OSError as exc:
        print(f"Warning: catalog updated, but metadata could not be written: {exc}", file=sys.stderr)
    print(f"Updated GeneReviews catalog: {output}")
    print(f"Records: {len(records)}")
    print(f"Metadata: {metadata_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

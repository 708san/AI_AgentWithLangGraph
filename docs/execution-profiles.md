# Canonical execution profiles

`configs/execution_profiles.json` describes the supported existing entry
points without executing them. It is the bridge between the current script
layout and the managed Run layer.

```bash
python -m project_ops list-profiles
```

Each profile records:

- purpose
- entrypoint
- Run kind
- input types
- output types
- evidence mode
- whether external APIs are expected
- request-result cache default, when the profile exposes a cache mode

Image-case single and batch runners default to `--cache-mode disabled`. For
experiments, `--cache-mode experiment` enables literature, HPO web, and PCF
caches; `--cache-mode pcf-only` enables only the PCF cache. A GestaltMatcher
image cache is selected independently with `--gestalt-matcher-cache-dir`. The
GeneReviews chapter catalog is shared static knowledge at
`agent/data/knowledge/gene_reviews_catalog.json`; diagnosis runs read it but do
not refresh it. Administrators update it explicitly with
`python -m agent.admin.update_gene_reviews_catalog`.

When request-result caching is enabled, the runners use the fixed, git-ignored
`local_artifacts/cache/` location by default, with separate `literature`,
`hpo_web_v2`, and `pcf` subdirectories. Set
`AI_AGENT_EXPERIMENT_CACHE_ROOT` to select an alternate cache root. Cache misses
use the normal provider request path and save successful results there. PCF
cache entries retain the adapter's top-five ranked results. `--pcf-cache-dir` remains the separate option
for a prepopulated, cache-only batch. The batch runner defaults to 10
concurrent cases; set `--max-parallel-cases` to tune it. Cache-mode policy and
paths are owned by `scripts/experiments/image_case_cache_policy.py`, outside
the agent.

The profiles are descriptions, not a replacement for the scripts yet. A later
refactor can use them to select the canonical command while preserving a
compatibility adapter for existing callers.

The adapter is available now:

```bash
python -m project_ops run-profile \
  --profile-id phenopacket.single_v2 \
  --run-id single_v2_001 \
  --script-args --input case.json --model gpt-5-4
```

The selected script is still the original entrypoint. The adapter adds Run
conditions, stdout/stderr capture, status updates, and optional output
validation around it.

## Fixed-fixture compatibility gate

Before moving orchestration into a new runtime module, compare two saved
artifact directories without calling a diagnosis API:

```bash
python -m project_ops compare-artifacts \
  --profile-id phenopacket.single_v2 \
  --baseline-dir path/to/old-artifacts \
  --candidate-dir path/to/managed-artifacts \
  --report local_artifacts/reports/compatibility/single_v2.json \
  --assert-equivalent
```

The checker requires `external_response.json` for this profile and treats
`public_response.json` and `state.json` as optional artifacts. It records
missing files, invalid JSON, response validation results, and JSON differences.
Run-location metadata such as `imagePath` and timing fields is excluded from
the semantic comparison; diagnosis content is not.

This is an offline gate. It does not silently rerun an external API or change
the external response contract. If the external response shape changes, record
the new output version and review the resulting compatibility report as a
separate contract change.


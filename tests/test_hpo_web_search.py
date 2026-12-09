import unittest
from types import SimpleNamespace
from unittest.mock import patch

from agent.tools.HPOwebReserch import (
    _fallback_queries,
    generate_queries,
    search_hpo_terms,
    summarize_content,
)
from agent.tools.diseaseSearch import summarize_text


class HPOWebSearchTests(unittest.TestCase):
    def test_fallback_prefers_distinctive_cross_system_terms(self):
        labels = [
            "Short philtrum",
            "Open mouth",
            "High palate",
            "Pointed chin",
            "Rod-cone dystrophy",
            "Sensorineural hearing impairment",
            "Short stature",
            "Global developmental delay",
        ]

        queries = _fallback_queries(labels)

        self.assertEqual(len(queries), 4)
        self.assertIn("Rod-cone dystrophy", queries[0])
        self.assertIn("Sensorineural hearing impairment", queries[0])

    def test_generate_queries_uses_fallback_without_llm(self):
        queries = generate_queries({}, ["Rod-cone dystrophy", "Short stature"])

        self.assertEqual(queries, ['"Rod-cone dystrophy" "Short stature" genetic syndrome'])

    def test_generate_queries_extracts_typed_text_blocks_and_fills_to_four(self):
        llm = SimpleNamespace(
            generate=lambda _prompt: SimpleNamespace(
                content=[
                    {"type": "text", "text": "1. retinal dystrophy hearing loss syndrome"},
                    {"type": "text", "text": "2. microcephaly developmental delay disorder"},
                ]
            )
        )

        queries = generate_queries(
            {"llm": llm},
            ["Rod-cone dystrophy", "Short stature", "Microcephaly", "Feeding difficulties"],
        )

        self.assertEqual(queries[:2], [
            "retinal dystrophy hearing loss syndrome",
            "microcephaly developmental delay disorder",
        ])
        self.assertEqual(len(queries), 4)

    def test_summarize_content_accepts_responses_api_text_blocks(self):
        llm = SimpleNamespace(
            generate=lambda _prompt: SimpleNamespace(
                content=[
                    {"type": "text", "text": "Disease: Example syndrome"},
                    {"type": "text", "text": "Key Phenotypes: hypotonia"},
                ]
            )
        )

        summary = summarize_content({"llm": llm}, "clinical article")

        self.assertEqual(
            summary,
            "Disease: Example syndrome\nKey Phenotypes: hypotonia",
        )

    def test_disease_summary_accepts_responses_api_text_blocks(self):
        llm = SimpleNamespace(
            generate=lambda _prompt: SimpleNamespace(
                content=[{"type": "text", "text": "Disease: Example syndrome"}]
            )
        )

        self.assertEqual(
            summarize_text("clinical article", llm),
            "Disease: Example syndrome",
        )

    def test_search_failure_is_supplemental_and_returns_empty(self):
        with patch("agent.tools.HPOwebReserch.DDGS", side_effect=RuntimeError("network down")):
            result = search_hpo_terms({
                "hpoDict": {"HP:1": "Rod-cone dystrophy", "HP:2": "Short stature"},
                "llm": None,
                "webresources": [],
            })

        self.assertEqual(result, [])


if __name__ == "__main__":
    unittest.main()

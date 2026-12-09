import json
import unittest
from unittest.mock import patch

from agent.tools import disease_information_search as search


class GeneReviewsSearchTests(unittest.TestCase):
    def test_gene_reviews_accepts_only_matching_gene_reviews_chapter(self):
        esearch = "<eSearchResult><IdList><Id>123</Id></IdList></eSearchResult>"
        summary = {
            "result": {
                "uids": ["123"],
                "123": {
                    "uid": "123",
                    "title": "HFE-Related Hemochromatosis",
                    "accessionid": "NBK1440",
                    "bookaccessionid": "NBK1116",
                    "rtype": "chapter",
                    "bookinfo": '<Parent type="chapter"><Title>GeneReviews</Title></Parent>',
                },
            }
        }
        oai = """<OAI-PMH><GetRecord><metadata><title>HFE-Related Hemochromatosis</title>
        <p>Provider-authored disease information.</p></metadata></GetRecord></OAI-PMH>"""

        def text(_session, endpoint, _params):
            if endpoint.endswith("esearch.fcgi"):
                return esearch
            return oai

        catalog = [{
            "id": "NBK1440", "accession_id": "NBK1440",
            "title": "HFE-Related Hemochromatosis",
            "book_accession_id": "NBK1116", "record_type": "chapter",
            "book_url": "https://www.ncbi.nlm.nih.gov/books/NBK1440/",
        }]
        with patch.object(search, "_load_gene_reviews_catalog", return_value=catalog), patch.object(
            search, "_request_text", side_effect=text
        ), patch.object(search, "_request_json", return_value=summary):
            rows = search.search_gene_reviews_record("HFE-Related Hemochromatosis")

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["provider"], "GeneReviews")
        self.assertEqual(rows[0]["source_id"], "GeneReviews:NBK1440")
        self.assertIn("Provider-authored disease information", rows[0]["content"])

    def test_gene_reviews_does_not_fallback_to_unrelated_bookshelf_record(self):
        esearch = "<eSearchResult><IdList><Id>123</Id></IdList></eSearchResult>"
        summary = {
            "result": {
                "uids": ["123"],
                "123": {
                    "uid": "123",
                    "title": "References",
                    "accessionid": "NBK9999",
                    "bookaccessionid": "NBK0000",
                    "rtype": "section",
                    "bookinfo": "StatPearls",
                },
            }
        }
        with patch.object(search, "_load_gene_reviews_catalog", return_value=[]), patch.object(
            search, "_request_text", return_value=esearch), patch.object(
            search, "_request_json", return_value=summary
        ):
            rows = search.search_gene_reviews_record("HFE-Related Hemochromatosis")
        self.assertEqual(rows, [])

    def test_diagnostic_status_distinguishes_no_match(self):
        with patch.object(search, "search_medgen_record", return_value=[]), patch.object(
            search, "search_pubmed_articles_by_name", return_value=[]
        ), patch.object(search, "search_gene_reviews_record", return_value=[]):
            records, diagnostics = search.search_disease_information_with_diagnostics(
                "Unknown syndrome", omim_id="OMIM:999999", max_pubmed_results=1
            )

        self.assertEqual(records, [])
        statuses = {row["provider"]: row["retrieval_status"] for row in diagnostics}
        self.assertEqual(statuses["MedGen"], "search_no_match")
        self.assertEqual(statuses["PubMed"], "search_no_match")
        self.assertEqual(statuses["GeneReviews"], "search_no_match")
        self.assertTrue(all(row["include_in_llm"] is False for row in diagnostics))


if __name__ == "__main__":
    unittest.main()

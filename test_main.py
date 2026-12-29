import unittest
from unittest.mock import Mock

import chromadb

from main import PDF, Match, Selection, catalog, retrieve, validate


class PipelineTests(unittest.TestCase):
    def test_catalog(self):
        self.assertIn("Adidas", catalog(PDF)[1])

    def test_chunks_search_and_reuse(self):
        encoder = Mock()
        encoder.embed_documents.side_effect = lambda docs: [
            [1, 0] if "trail" in doc else [0, 1] for doc in docs
        ]
        encoder.embed_query.return_value = [2, 0]
        pages = {1: "casual", 3: "shoe " * 300 + "trail"}
        client = chromadb.EphemeralClient()
        for _ in range(2):
            hits = retrieve("trail", pages, client, encoder, "test")
            self.assertEqual([hit["page"] for hit in hits], [3, 1])
        encoder.embed_documents.assert_called_once()
        self.assertGreater(len(encoder.embed_documents.call_args.args[0]), 2)

    def test_grounding(self):
        context = [{"page": 2, "details": "Shoe\nPrice $50"}]
        result = validate(Selection(matches=[Match(page=p, reason="Light") for p in [4, 2, 2]]), context)
        self.assertEqual([r["facts"] for r in result], ["Price $50"])
        self.assertEqual(validate(Selection(matches=[]), context), [])

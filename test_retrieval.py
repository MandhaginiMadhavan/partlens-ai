import json
import os
import tempfile
import unittest
from test_optional_images import requires_catalogue_images
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from openai import OpenAIError

from app import Enquiry, NO_MATCH, REDIRECT, generate_reply, record_selection, verified_image
from retrieval import CATALOGUE, EMBEDDING_MODEL, SearchPlan, contextual_query, retrieve, screen_candidates, search_terms


class RetrievalTests(unittest.TestCase):
    def test_top_three_cache_reuse_and_invalidation(self):
        with tempfile.TemporaryDirectory() as directory:
            catalogue = Path(directory) / "products.json"
            cache = Path(directory) / "cache.json"
            products = json.loads(CATALOGUE.read_bytes())[:4]
            catalogue.write_text(json.dumps(products), encoding="utf-8")
            client = Mock()

            def embeddings(model, input):
                self.assertEqual(model, EMBEDDING_MODEL)
                vectors = [[0, 1], [2, 0], [1, 1], [-1, 0]] if len(input) == 4 else [[3, 0]]
                return SimpleNamespace(data=[
                    SimpleNamespace(index=i, embedding=vectors[i]) for i in reversed(range(len(vectors)))
                ])

            client.embeddings.create.side_effect = embeddings
            first = retrieve(client, "basin waste", catalogue, cache)
            self.assertEqual([p["product_id"] for p, _ in first],
                             [products[i]["product_id"] for i in (1, 2, 0)])
            self.assertAlmostEqual(first[1][1], 2 ** -0.5)
            cached = retrieve(client, "basin waste", catalogue, cache)
            for (cached_product, cached_score), (product, score) in zip(cached, first, strict=True):
                self.assertEqual(cached_product, product)
                self.assertAlmostEqual(cached_score, score)
            self.assertEqual(client.embeddings.create.call_count, 3)
            catalogue.write_text(json.dumps(products, indent=2), encoding="utf-8")
            retrieve(client, "basin waste", catalogue, cache)
            self.assertEqual(client.embeddings.create.call_count, 5)

    def test_context_includes_previous_turns(self):
        messages = [{"role": "user", "content": "I need a basin waste."},
                    {"role": "assistant", "content": "Is the cap round or square?"},
                    {"role": "user", "content": "Square."}]
        client = Mock()
        client.responses.parse.return_value.output_parsed = SearchPlan(query="square-cap basin waste")
        self.assertEqual(contextual_query(client, messages, "gpt-4o-mini").query, "square-cap basin waste")
        self.assertEqual(client.responses.parse.call_args.kwargs["input"], messages)

    @patch("app.retrieve")
    @patch("app.OpenAI")
    def test_unrelated_skips_embeddings(self, factory, search):
        client = factory.return_value.__enter__.return_value
        client.responses.parse.return_value.output_parsed = SearchPlan(query=None, scope="unrelated")
        client.responses.create.return_value.output_text = "I can help with bathroom parts."
        messages = [{"role": "user", "content": "What is the capital of France?"}]
        reply, _, debug, cards = generate_reply("test", messages)
        search.assert_not_called()
        client.responses.create.assert_not_called()
        self.assertEqual(reply, REDIRECT)
        self.assertEqual(debug, [])
        self.assertEqual(cards, [])

    @patch("app.retrieve")
    @patch("app.OpenAI")
    def test_evidence_and_fallback(self, factory, search):
        client = factory.return_value.__enter__.return_value
        client.responses.parse.return_value.output_parsed = SearchPlan(query="basin waste", categories=["basin waste"])
        client.responses.create.return_value.output_text = "What shape is the cap?"
        product = json.loads(CATALOGUE.read_bytes())[0]
        search.side_effect = [[(product, 0.75)], OpenAIError("embedding request failed")]
        messages = [{"role": "user", "content": "I need a basin waste."}]
        reply, _, debug, cards = generate_reply("test", messages)
        self.assertEqual(reply, "What shape is the cap?")
        self.assertEqual(cards, [])
        self.assertEqual(debug, [{"Product ID": product["product_id"], "Cosine similarity": 0.75,
                                  "Decision": "Eligible"}])
        request = client.responses.create.call_args.kwargs
        self.assertIn('"compatibility": null', request["instructions"])
        self.assertEqual(request["input"], messages)
        _, status, debug, cards = generate_reply("test", messages)
        self.assertIn("unavailable", status)
        self.assertEqual(debug, [])
        self.assertEqual(cards, [])

    @patch("app.retrieve")
    @patch("app.OpenAI")
    def test_topic_switch_and_insufficient_matches(self, factory, search):
        client = factory.return_value.__enter__.return_value
        client.responses.parse.return_value.output_parsed = SearchPlan(
            query="weak shower spray", categories=["handheld shower head"], new_topic=True, ready_to_recommend=True
        )
        client.responses.create.return_value.output_text = "What fitting is visible?"
        products = json.loads(CATALOGUE.read_bytes())
        basin = next(p for p in products if p["category"] == "basin waste")
        handset = next(p for p in products if p["category"] == "handheld shower head")
        search.return_value = [(basin, 0.95), (handset, 0.10)]
        messages = [{"role": "user", "content": "I need a basin waste."},
                    {"role": "assistant", "content": "Is it square?"},
                    {"role": "user", "content": "The shower spray is weak."}]
        reply, _, debug, cards = generate_reply("test", messages)
        self.assertTrue(reply.startswith(NO_MATCH))
        self.assertEqual(len(debug), 2)
        self.assertEqual(cards, [])
        request = client.responses.create.call_args.kwargs
        self.assertEqual(request["input"], messages[-1:])
        self.assertTrue(request["instructions"].endswith("[]"))

    @patch("app.OpenAI")
    def test_selection_and_none_preserve_history_and_ground_reply(self, factory):
        client = factory.return_value.__enter__.return_value
        client.responses.create.return_value.output_text = "What fixture do you have?"
        product = json.loads(CATALOGUE.read_bytes())[0]
        messages = [{"role": "assistant", "content": "Here is a candidate.", "products": [product]}]
        self.assertEqual(record_selection(messages, product), product["product_id"])
        _, _, _, cards = generate_reply("test", messages, messages[-1]["selection"])
        self.assertEqual(cards, [])
        request = client.responses.create.call_args.kwargs
        self.assertIn(product["product_id"], request["instructions"])
        self.assertNotIn("products", request["input"][0])
        self.assertEqual(messages[0]["products"], [product])
        self.assertIsNone(record_selection(messages, {}))
        generate_reply("test", messages, messages[-1]["selection"])
        self.assertIn("rejected all", client.responses.create.call_args.kwargs["instructions"])
        client.responses.parse.assert_not_called()

    @requires_catalogue_images()
    def test_verified_local_paths(self):
        for product in json.loads(CATALOGUE.read_bytes()):
            self.assertTrue(verified_image(product).is_file())
        for path in ("https://example.com/photo.jpg", "data/images/missing.jpg", "data/images/../../app.py"):
            self.assertIsNone(verified_image({"image_path": path}))

    def test_requirements_chat_hides_saved_product_cards(self):
        from streamlit.testing.v1 import AppTest

        products = json.loads(CATALOGUE.read_bytes())[:3]
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test"}):
            app = AppTest.from_file("app.py")
            app.session_state["messages"] = [
                {"role": "user", "content": "Show me parts."},
                {"role": "assistant", "content": "Here are some candidates.", "products": products},
            ]
            app.run()
            self.assertFalse(app.exception)
            self.assertEqual(len(app.get("imgs")), 0)
            self.assertEqual(len(app.session_state["messages"]), 2)

    def test_real_catalogue_queries_with_controlled_scores(self):
        products = json.loads(CATALOGUE.read_bytes())
        scored = [(product, 0.12) for product in products]
        for query, expected in (("square basin waste", "BP002"), ("sqaure basn waste", "BP002"),
                                ("square sink plug", "BP002"), ("mixer tap levr", "TH001"),
                                ("faucet handle", "TH001")):
            with self.subTest(query=query):
                terms, categories = search_terms(query, ["basin mixer tap"])
                matches, _ = screen_candidates(scored, terms, categories, set())
                self.assertEqual([p["product_id"] for p in matches], [expected])
                matches, _ = screen_candidates(scored, terms, categories, {expected})
                self.assertEqual(matches, [])

    @patch("app.retrieve")
    @patch("app.OpenAI")
    @requires_catalogue_images("data/images/HS001.jpg.jpeg", "data/images/HS002.jpg.jpeg", "data/images/501.jpg")
    def test_selected_product_persists_until_topic_changes(self, factory, search):
        client = factory.return_value.__enter__.return_value
        products = json.loads(CATALOGUE.read_bytes())
        selected = next(p for p in products if p["product_id"] == "BP002")
        search.return_value = [(product, 0.45) for product in products]
        client.responses.create.return_value.output_text = "I can’t verify the price from this catalogue."
        client.responses.parse.return_value.output_parsed = SearchPlan(
            query="square basin waste", intent="price", ready_to_recommend=True
        )
        enquiry = Enquiry(selected=selected, rejected={"BP001"})
        messages = [{"role": "user", "content": "How much is it?"}]
        _, _, _, cards = generate_reply("test", messages, enquiry=enquiry)
        self.assertEqual(cards, [])
        self.assertEqual(enquiry.selected, selected)
        self.assertIn("BP002", client.responses.create.call_args.kwargs["instructions"])
        messages.append({"role": "user", "content": "Show me a shower hose instead."})
        client.responses.parse.return_value.output_parsed = SearchPlan(
            query="shower hose", intent="product_search", show_images=True, new_topic=True
        )
        _, _, _, cards = generate_reply("test", messages, enquiry=enquiry)
        self.assertEqual(len(cards), 3)
        self.assertTrue(all(p["category"] == "shower hose" for p in cards))
        self.assertIsNone(enquiry.selected)
        self.assertFalse(enquiry.rejected)
        self.assertEqual(enquiry.start, 1)

    @patch("app.retrieve", return_value=[])
    @patch("app.OpenAI")
    def test_absent_flush_valve_in_scope(self, factory, _search):
        client = factory.return_value.__enter__.return_value
        client.responses.parse.return_value.output_parsed = SearchPlan(query=None, scope="unrelated")
        client.responses.create.return_value.output_text = "What problem are you seeing after flushing?"
        reply, _, _, cards = generate_reply("test", [{"role": "user", "content": "I need a toilet flush valve"}])
        self.assertTrue(reply.startswith(NO_MATCH))
        self.assertEqual(cards, [])

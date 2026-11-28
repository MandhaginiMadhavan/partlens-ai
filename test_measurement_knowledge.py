import json
import tempfile
import unittest
from test_optional_images import requires_catalogue_images
from pathlib import Path
from unittest.mock import Mock, patch

from app import respond_to_turn
from catalogue_check import check_catalogue
from conversation import Finding, Requirements, Turn, gather
from image_search import search_image
from types import SimpleNamespace
from knowledge import SOURCES, knowledge_reply, retrieve_knowledge, route_intent
from measurements import compare_measurements, extract_measurements, to_mm


class MeasurementKnowledgeTests(unittest.TestCase):
    def test_conversion_and_extraction_from_customer_text(self):
        self.assertEqual(to_mm("1 1/2", "inches"), 38.1)
        self.assertEqual(to_mm("2,5", "cm"), 25.0)
        self.assertEqual(extract_measurements("Diameter is 2.5 cm, 4 inches long and 30 mm wide."),
                         {"diameter": 25.0, "length": 101.6, "width": 30.0})
        self.assertEqual(extract_measurements("Thread diameter 21 mm and G 1/2"),
                         {"thread_diameter": 21.0, "thread_size": "G 1/2"})
        self.assertEqual(extract_measurements("25 mm", "connection_diameter"), {"connection_diameter": 25.0})
        self.assertEqual(extract_measurements("I don't know"), {})
        self.assertEqual(extract_measurements("G 1/2"), {"thread_size": "G 1/2"})
        self.assertEqual(extract_measurements("Hose is 150 cm"), {"length": 1500})
        self.assertEqual(extract_measurements("About 150 cm long"), {})

    def test_specs_must_be_verified_and_conflicts_exclude(self):
        def product(product_id, dimension=None, verified=False):
            return {"product_id": product_id, "product_name": product_id, "category": "shower hose",
                    "measurements": {"length": {"value": dimension, "unit": "cm",
                                                "verified": verified, "source": "Test fixture"}}}
        exact = product("fit", 150, True)
        conflict = product("wrong", 100, True)
        missing = product("unknown", 100)
        self.assertEqual(compare_measurements({"length": 1500}, exact), {"length": "matching"})
        self.assertEqual(compare_measurements({"length": 1500}, conflict), {"length": "conflicting"})
        self.assertEqual(compare_measurements({"length": 1500}, missing), {"length": "unavailable"})
        with tempfile.TemporaryDirectory() as folder:
            catalogue = Path(folder) / "products.json"
            catalogue.write_text(json.dumps([conflict, missing, exact]), encoding="utf-8")
            coverage = check_catalogue({"category": "shower hose"}, catalogue, measurements={"length": 1500})
            self.assertEqual([candidate["product_id"] for candidate in coverage.products], ["fit"])
            catalogue.write_text(json.dumps([conflict, missing]), encoding="utf-8")
            coverage = check_catalogue({"category": "shower hose"}, catalogue, measurements={"length": 1500})
            self.assertEqual(coverage.kind, "partial match")
            self.assertEqual(coverage.products[0]["product_id"], "unknown")
            self.assertIn("unavailable", coverage.products[0]["measurement_notes"][0])
        self.assertEqual(compare_measurements({"thread_diameter": 12.7}, {
            "measurements": {"thread_size": {"value": "G 1/2", "verified": True, "source": "Test fixture"}}
        }), {"thread_diameter": "unavailable"})

    def test_verified_knowledge_and_missing_information(self):
        passage, source = retrieve_knowledge("slotted basin waste with overflow", "knowledge")
        self.assertIn("unslotted", passage)
        self.assertIn(source, SOURCES)
        answer, source = knowledge_reply("Convert 2 inches to mm", "measurement")
        self.assertIn("50.8 mm", answer)
        self.assertEqual(source, "NIST length units")
        answer, source = knowledge_reply("How do I measure a bath tap?", "measurement", "bath tap")
        self.assertIn("centre", answer)
        self.assertEqual(source, "Bristan tap fitting drawings")
        answer, source = knowledge_reply("How do I measure this?", "measurement")
        self.assertIn("Which part", answer)
        self.assertIsNone(source)

    def test_intents_switch_without_losing_product_context(self):
        state = Requirements(details={"category": "shower hose"}, measurements={"length": 1200})
        for text, expected in (
            ("How do I measure it?", "measurement"),
            ("What about a bath tap?", "measurement"),
            ("What is a slotted basin waste?", "knowledge"),
            ("My toilet keeps running after flushing.", "troubleshooting"),
            ("Can I speak to a human?", "human"),
        ):
            reply, cards = respond_to_turn(None, [{"role": "user", "content": text}], state)
            self.assertTrue(reply)
            self.assertFalse(cards)
            self.assertEqual(state.last_intent, expected)
        self.assertEqual(state.measurements, {"length": 1200})
        self.assertEqual(state.details["category"], "shower hose")
        self.assertEqual(route_intent("I want a replacement hose"), "recommendation")
        self.assertEqual(route_intent("", has_photo=True), "identification")
        with patch("app.gather", return_value="What connection does it have?") as planner:
            respond_to_turn(Mock(), [{"role": "user", "content": "I want a replacement hose"}], state)
        planner.assert_called_once()
        self.assertEqual(state.last_intent, "recommendation")

    def test_product_topic_change_clears_old_measurements(self):
        client = Mock()
        client.responses.parse.return_value = SimpleNamespace(output_parsed=Turn(
            findings=[Finding(field="category", value="basin waste")], new_enquiry=True, ready=False,
            summary=None, reply="I can help.", question_field="shape", question="Is the cap round?",
            offer_photo=False,
        ))
        state = Requirements(details={"category": "shower hose"}, measurements={"length": 1500})
        gather(client, "test", [{"role":"user", "content":"New part: basin waste, 4 cm across."}], state)
        self.assertEqual(state.measurements, {"diameter": 40})

    @patch("image_search.catalogue_vectors", return_value=[[1, 0], [.96, .28]])
    @patch("image_search.catalogue_images")
    @requires_catalogue_images("data/images/501.jpg")
    def test_visual_shortlist_removes_confirmed_dimension_conflict(self, entries, vectors):
        base = {"category": "shower hose", "attributes": {}}
        products = [
            {**base, "product_id": label, "measurements": {
                "length": {"value": value, "unit": "cm", "source": "Test fixture", "verified": True}
            }} for label, value in (("wrong", 100), ("fit", 150))
        ]
        entries.return_value = [(product, "", None) for product in products]
        photo = Path("data/images/501.jpg").read_bytes()
        cards = search_image(photo, {"category": "shower hose"}, measurements={"length": 1500},
                             embedder=Mock(return_value=[[1, 0]]), classifier=lambda _: "shower hose")
        self.assertEqual([item["product_id"] for item in cards], ["fit"])
        self.assertIn("matching", cards[0]["measurement_notes"][0])

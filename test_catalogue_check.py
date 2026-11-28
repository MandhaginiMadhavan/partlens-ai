import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from catalogue_check import check_catalogue
from conversation import Finding, Requirements, Turn, gather


class CatalogueCoverageTests(unittest.TestCase):
    def test_requested_shower_head_attributes(self):
        base = {"category": "shower head", "type": "handheld", "shape": "round"}
        blue = check_catalogue(base | {"colour": "blue"})
        self.assertEqual(blue.kind, "partial match")
        self.assertIn("blue requested, silver listed", blue.message)
        self.assertIn("human adviser", blue.next_question)
        silver = check_catalogue(base | {"colour": "silver"})
        self.assertEqual(silver.kind, "exact match")
        self.assertIn("Round handheld shower head", silver.message)
        self.assertIn("verify fit", silver.next_question)
        unknown_fit = check_catalogue(base | {"colour": "silver", "connection": "threaded"})
        self.assertEqual(unknown_fit.kind, "partial match")
        self.assertIn("doesn’t confirm connection", unknown_fit.message)

    def test_unsupported_product(self):
        result = check_catalogue({"category": "toilet flush valve"})
        self.assertEqual(result.kind, "no match")
        self.assertIn("doesn’t list toilet flush valve", result.message)
        self.assertIn("human adviser", result.next_question)

        client = Mock()
        client.responses.parse.return_value.output_parsed = Turn(
            findings=[Finding(field="category", value="toilet flush valve")],
            new_enquiry=False, ready=False, summary=None, reply="I can help.",
            question_field="type", question="What type of flush valve is it?", offer_photo=False,
        )
        reply = gather(client, "gpt-4o-mini", [
            {"role": "user", "content": "I need a toilet flush valve."}
        ], Requirements(), catalogue_check=check_catalogue)
        self.assertIn("doesn’t list toilet flush valve", reply)
        self.assertNotIn("What type", reply)
        self.assertEqual(reply.count("?"), 1)

    def test_expanded_shower_and_tap_categories_stay_distinct(self):
        fixed = check_catalogue({"category": "shower head", "type": "fixed", "shape": "square"})
        self.assertEqual(fixed.kind, "exact match")
        self.assertEqual([p["product_id"] for p in fixed.products], ["101"])
        bath = check_catalogue({"category": "bath mixer tap", "colour": "silver"})
        self.assertEqual({p["product_id"] for p in bath.products}, {"401", "402", "405"})

    def test_completed_chat_checks_catalogue_and_asks_one_next_step(self):
        client = Mock()
        details = {"category": "shower head", "type": "handheld", "shape": "round", "colour": "blue"}
        client.responses.parse.return_value = SimpleNamespace(output_parsed=Turn(
            findings=[Finding(field=field, value=value) for field, value in details.items()],
            new_enquiry=False, ready=True, summary="You need a round blue handheld shower head.",
            reply="Thanks.", question_field=None, question=None, offer_photo=False,
        ))
        reply = gather(client, "gpt-4o-mini", [
            {"role": "user", "content": "I need a round blue handheld shower head."}
        ], Requirements(), catalogue_check=check_catalogue)
        self.assertTrue(reply.startswith("You need a round blue handheld shower head."))
        self.assertIn("partial match", reply)
        self.assertIn("blue requested, silver listed", reply)
        self.assertEqual(reply.count("?"), 1)
        self.assertNotIn("out of stock", reply)

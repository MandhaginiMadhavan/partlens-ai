import io
import os
import unittest
from test_optional_images import requires_catalogue_images
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from app import make_user_message, respond_to_turn
from conversation import Finding, Requirements, Turn, gather


PHOTO = Path("data/images/101.jpg")


def turn(**changes):
    return SimpleNamespace(output_parsed=Turn(**({
        "findings": [], "new_enquiry": False, "ready": False, "summary": None,
        "reply": "", "question_field": None, "question": None, "offer_photo": False,
    } | changes)))


class MultimodalChatTests(unittest.TestCase):
    def test_symptom_and_single_followup(self):
        client = Mock()
        client.responses.parse.side_effect = [
            turn(findings=[Finding(field="problem", value="toilet keeps running")],
                 reply="Can you see water running?"),
            turn(question_field="features", question="Is water still trickling into the bowl? Is it loud?"),
        ]
        state = Requirements()
        reply = gather(client, "test", [{"role": "user", "content": "Toilet keeps running"}], state)
        self.assertEqual(reply, "Is water still trickling into the bowl?")
        self.assertIn("features", state.asked)

    def test_photo_is_requested_once_and_decline_allows_text(self):
        client = Mock()
        client.responses.parse.side_effect = [
            turn(reply="I can help.", offer_photo=True, question_field="brand", question="What brand is it?"),
            turn(reply="We can continue.", offer_photo=True,
                 question_field="shape", question="What shape is the part?"),
        ]
        state = Requirements()
        first = {"role": "user", "content": "I need to identify a spare part."}
        reply = gather(client, "test", [first], state)
        self.assertIn("attach a close-up", reply)
        reply = gather(client, "test", [first, {"role": "user", "content": "I can't provide a photo."}], state)
        self.assertNotIn("attach a close-up", reply)
        self.assertIn("What shape", reply)
        self.assertFalse(state.offer_photo)

    @patch("app.rank_turn_cards")
    @patch("app.image_match_reply")
    @patch("app.gather")
    @requires_catalogue_images("data/images/101.jpg")
    def test_image_only_combined_and_model_failure(self, planner, visual, fusion):
        photo = io.BytesIO(PHOTO.read_bytes())
        user = make_user_message(SimpleNamespace(text="", files=[photo]))
        self.assertTrue(user["photo"])
        requirements = Requirements()
        visual.return_value = ("Visually similar. Fit unverified.", [{"product_id": "101"}])
        fusion.side_effect = lambda client, cards, state: cards
        _, cards = respond_to_turn(Mock(), [user], requirements)
        self.assertEqual(cards[0]["product_id"], "101")
        planner.assert_not_called()
        user["content"] = "I need a square fixed shower head."
        def update(client, model, messages, state, **kwargs):
            state.details.update(category="fixed shower head", shape="square")
            return "What finish is it?"
        planner.side_effect = update
        reply, _ = respond_to_turn(Mock(), [user], requirements)
        self.assertNotIn("What finish", reply)
        self.assertEqual(visual.call_args.args[1].details["shape"], "square")
        fusion.assert_called()
        visual.return_value = ("Photo matching is unavailable right now.", [])
        reply, cards = respond_to_turn(Mock(), [user], requirements)
        self.assertIn("What finish", reply)
        self.assertEqual(cards, [])

    @patch("app.retrieve")
    def test_text_rag_refines_visually_close_candidates(self, retrieval):
        from app import rank_turn_cards

        cards = [{"product_id": "101", "visual_similarity": .92},
                 {"product_id": "103", "visual_similarity": .91}]
        retrieval.return_value = [({"product_id": "101"}, .2), ({"product_id": "103"}, .8)]
        state = Requirements(details={"category": "fixed shower head"})
        self.assertEqual(rank_turn_cards(Mock(), cards, state)[0]["product_id"], "103")

    @patch("app.image_match_reply", return_value=("Which part are you looking to replace?", []))
    @patch("app.gather", return_value="What finish is it?")
    @requires_catalogue_images("data/images/101.jpg")
    def test_conflicting_photo_takes_priority_over_text_question(self, planner, vision):
        state = Requirements(details={"category": "bath tap"})
        def update(client, model, messages, requirements, **kwargs):
            requirements.asked.add("finish")
            requirements.last_question = "finish"
            return "What finish is it?"
        planner.side_effect = update
        user = make_user_message(SimpleNamespace(text="A bath tap", files=[io.BytesIO(PHOTO.read_bytes())]))
        reply, cards = respond_to_turn(Mock(), [user], state)
        self.assertEqual(reply, "Which part are you looking to replace?")
        self.assertFalse(cards)
        self.assertNotIn("finish", state.asked)

    @requires_catalogue_images("data/images/101.jpg")
    def test_streamlit_reruns_do_not_reprocess_photo(self):
        from streamlit.testing.v1 import AppTest

        user = make_user_message(SimpleNamespace(text="", files=[io.BytesIO(PHOTO.read_bytes())]))
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test"}), patch(
            "image_search.search_image", return_value=[]
        ) as match:
            app = AppTest.from_file("app.py", default_timeout=10)
            app.session_state["messages"] = [user]
            app.session_state["retry_reply"] = True
            app.run()
            app.run()
            self.assertFalse(app.exception)
            self.assertEqual(len(app.session_state["messages"]), 2)
            self.assertEqual(match.call_count, 1)
            self.assertEqual(len(app.get("imgs")), 1)

    @requires_catalogue_images("data/images/101.jpg", "data/images/202.jpg")
    def test_photo_candidates_offer_one_review_button(self):
        import json
        from streamlit.testing.v1 import AppTest
        from retrieval import CATALOGUE

        candidate = next(p for p in json.loads(CATALOGUE.read_bytes()) if p["product_id"] == "202")
        user = make_user_message(SimpleNamespace(text="", files=[io.BytesIO(PHOTO.read_bytes())]))
        with patch.dict(os.environ, {"OPENAI_API_KEY": "", "PARTLENS_ENABLE_TICKETS": "0"}), patch(
            "image_search.search_image", return_value=[candidate]
        ):
            app = AppTest.from_file("app.py", default_timeout=10)
            app.session_state["messages"] = [user]
            app.session_state["retry_reply"] = True
            app.run()
            buttons = [button for button in app.button if button.label == "Request specialist review"]
            self.assertEqual(len(buttons), 1)
            buttons[0].click().run()
            self.assertTrue(any("202" in summary.value for summary in app.code))
            self.assertFalse(any(button.label == "Request specialist review" for button in app.button))

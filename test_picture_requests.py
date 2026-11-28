import os
import unittest
from test_optional_images import requires_catalogue_images
from unittest.mock import Mock, patch

from app import photo_request_reply
from conversation import Requirements, gather, record_finding


class PictureRequestTests(unittest.TestCase):
    def setUp(self):
        self.state = Requirements(summary_sent=True, details={
            "category": "shower head", "type": "handheld", "shape": "round"
        })

    def test_greeting_preserves_state(self):
        client = Mock()
        reply = gather(client, "gpt-4o-mini", [{"role": "user", "content": "Hello!"}], self.state)
        self.assertTrue(reply.startswith("Hi!"))
        self.assertTrue(self.state.summary_sent)
        client.responses.parse.assert_not_called()

    @requires_catalogue_images("data/images/SH001.jpg.jpeg")
    def test_finish_does_not_overwrite_colour(self):
        record_finding(self.state, "colour", "shiny silver")
        record_finding(self.state, "colour", "silver and reflective")
        record_finding(self.state, "colour", "reflective")
        self.assertEqual(self.state.details["colour"], "silver")
        self.assertEqual(self.state.details["finish"], "reflective")
        _, cards = photo_request_reply("show me", self.state)
        self.assertTrue(cards)
        self.assertTrue(all("match_notes" not in item for item in cards))

    @requires_catalogue_images("data/images/SH001.jpg.jpeg")
    def test_consent_returns_only_catalogue_cards_with_partial_match_notes(self):
        self.state.details.update(colour="blue", connection="threaded")
        for phrase in ("show me", "show the pics", "can I see it?", "show the alternative"):
            with self.subTest(phrase=phrase):
                reply, cards = photo_request_reply(phrase, self.state)
                self.assertNotIn("You need", reply)
                self.assertEqual(cards[0]["product_id"], "SH001")
                self.assertIn("blue requested, silver listed", cards[0]["match_notes"])
                self.assertIn("doesn’t confirm connection", cards[0]["match_notes"])
        self.assertIsNone(photo_request_reply("Don't show me pictures", self.state))

    @requires_catalogue_images("data/images/SH001.jpg.jpeg")
    def test_streamlit_displays_requested_images_and_records_choice(self):
        from streamlit.proto.WidgetStates_pb2 import WidgetState
        from streamlit.testing.v1 import AppTest
        from streamlit.testing.v1.element_tree import ChatInput

        def chat_state(widget):
            # AppTest 1.46 emits legacy text-only state even for attachment-enabled chat.
            state = WidgetState(id=widget.id)
            if widget._value is not None:
                state.chat_input_value.data = widget._value
            return state

        self.state.details.update(colour="blue", connection="threaded")
        for message, expected in (("the first one", "SH001"), ("none of these", None)):
            with self.subTest(message=message), patch.dict(os.environ, {"OPENAI_API_KEY": "test"}), patch.object(
                ChatInput, "_widget_state", property(chat_state)
            ):
                app = AppTest.from_file("app.py")
                app.session_state["requirements"] = self.state.model_copy(deep=True)
                app.run()
                self.assertFalse(app.get("imgs"))
                app.chat_input[0].set_value("show the alternative").run()
                self.assertFalse(app.exception)
                self.assertEqual(len(app.get("imgs")), 1)
                self.assertFalse(any(b.label in {"Select Product", "None of These"} for b in app.button))
                app.chat_input[0].set_value(message).run()
                self.assertFalse(app.exception)
                self.assertEqual(app.session_state["requirements"].selected_product_id, expected)
                self.assertEqual(len(app.get("imgs")), 1)

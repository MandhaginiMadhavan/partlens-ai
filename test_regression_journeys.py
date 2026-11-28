import io
import json
import os
import tempfile
import unittest
from test_optional_images import requires_catalogue_images
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from app import make_user_message, record_selection, respond_to_turn
from catalogue_check import check_catalogue
from conversation import Requirements, record_finding
from retrieval import CATALOGUE
from tickets import database, list_tickets, load_ticket


class JourneyRegressionTests(unittest.TestCase):
    def setUp(self):
        self.state = Requirements()
        self.messages = []
        self.client = Mock()

    def send(self, text, photo=None):
        user = make_user_message(SimpleNamespace(text=text, files=[io.BytesIO(photo)] if photo else []))
        self.messages.append(user)
        previous_question = self.state.last_question
        reply, cards = respond_to_turn(self.client, self.messages, self.state)
        self.messages.append({"role": "assistant", "content": reply, "requested_cards": cards,
                              "intent": self.state.last_intent, "explanation": user.get("context_explanation", False),
                              "question_field": self.state.last_question if "?" in reply
                              and self.state.last_question != previous_question else None})
        return reply, cards

    def test_handset_type_survives_a_technical_early_return(self):
        from conversation import Turn

        self.send("My shower handset drips at the connection to the shower hose.")
        self.assertEqual(self.state.details["type"], "handheld")
        self.client.responses.parse.side_effect = [
            SimpleNamespace(output_parsed=Turn(
                findings=[], new_enquiry=False, ready=False, summary=None, reply="I can help.",
                question_field="connection", question="Is the handset fixed or mounted on a hose?",
                offer_photo=False,
            )),
            SimpleNamespace(output_parsed=SimpleNamespace(
                question_field="shape", question="What shape is the spray face?"
            )),
        ]
        reply, _ = self.send("I'd like to swap it for a new one.")
        self.assertIn("What shape", reply)
        self.assertNotIn("fixed", reply)

    def test_troubleshooting_answer_can_switch_to_replacement(self):
        from conversation import Finding, Turn

        first = ("My handheld shower head is leaking where it connects to the hose. "
                 "I want to replace it, but I'm not sure which one will fit.")
        for followup in (
            "Yes, only when the shower is running. I would prefer to replace the shower head.",
            "Only with the water running. I want a new one.",
            "It happens when the shower is running. I'd rather swap it for a new one.",
        ):
            with self.subTest(followup=followup):
                self.state = Requirements()
                self.messages = []
                self.client.reset_mock()
                first_reply, _ = self.send(first)
                self.assertIn("only while the shower is running", first_reply)
                self.client.responses.parse.assert_not_called()
                self.state.details["colour"] = "silver"
                self.state.measurement_inputs["approximate_connection"] = "about 21 mm"
                self.client.responses.parse.return_value = SimpleNamespace(output_parsed=Turn(
                    findings=[Finding(field="problem", value="Only when running")],
                    new_enquiry=True, ready=False, summary=None, reply="I can help.",
                    question_field="shape", question="What shape is your shower head?", offer_photo=False,
                ))
                reply, _ = self.send(followup)
                self.assertIn("What shape", reply)
                self.assertEqual(self.state.last_intent, "recommendation")
                self.assertEqual(self.state.details["problem"], first)
                self.assertEqual(self.state.details["category"], "handheld shower head")
                self.assertEqual(self.state.details["type"], "handheld")
                self.assertEqual(self.state.details["colour"], "silver")
                self.assertEqual(self.state.details["outcome"], "find a replacement")
                self.assertEqual(self.state.start, 0)
                self.assertEqual(self.state.measurement_inputs["approximate_connection"], "about 21 mm")
                history = self.client.responses.parse.call_args.kwargs["input"]
                self.assertEqual([entry["content"] for entry in history], [first, first_reply, followup])

    def test_empty_planner_reply_logs_without_customer_text(self):
        with patch("app.gather", return_value=""), self.assertLogs("app", level="WARNING") as logs:
            reply, _ = self.send("Private test phrase")
        self.assertTrue(reply)
        self.assertIn("empty reply", logs.output[0])
        self.assertNotIn("Private test phrase", logs.output[0])

    def test_chat_selection_ambiguity_rejection_and_summary(self):
        products = {p["product_id"]: p for p in json.loads(CATALOGUE.read_bytes())}
        self.state.details = {"category": "handheld shower head", "problem": "Leak at the hose joint",
                              "colour": "silver"}
        self.state.measurements["thread_diameter"] = 21
        self.messages.append({"role": "assistant", "content": "Possible matches.",
                              "requested_cards": [products["SH001"], products["SH002"]]})
        for phrase in ("the round one", "that looks like mine"):
            reply, _ = self.send(phrase)
            self.assertIn("Which one", reply)
            self.assertIsNone(self.state.selected_product_id)
        with patch.dict(os.environ, {"PARTLENS_ENABLE_TICKETS": "1"}):
            reply, _ = self.send("Please give me a summary to copy.")
            self.assertIn("copyable", reply)
            summary = self.messages[-2]["specialist_summary"]
            self.assertIn("Selected by customer: No product selected", summary)
            self.assertIn("Recommended candidates:", summary)
            self.assertNotIn("specialist_request", self.messages[-2])
        reply, _ = self.send("SH001")
        self.assertIn("Fit still needs to be verified", reply)
        self.assertEqual(self.state.selected_product_id, "SH001")
        reply, cards = self.send("Will it fit?")
        self.assertFalse(cards)
        self.assertIn("SH001", reply)
        self.assertIn("21 mm", reply)
        with patch.dict(os.environ, {"PARTLENS_ENABLE_TICKETS": "0"}):
            reply, _ = self.send("Can a specialist check the fitting?")
            self.assertIn("disabled", reply)
            summary = self.messages[-2]["specialist_summary"]
            for expected in ("Leak at the hose joint", "silver", "21 mm", "SH001", "SH002", "Outstanding compatibility"):
                self.assertIn(expected, summary)
            self.assertNotIn("specialist_request", self.messages[-2])
        reply, _ = self.send("None of these match what I need.")
        self.assertIn("leave those options out", reply)
        self.assertEqual(self.state.rejected_ids, {"SH001", "SH002"})
        self.assertIsNone(self.state.selected_product_id)
        self.assertEqual(self.state.measurements["thread_diameter"], 21)
        self.assertEqual(self.state.details["colour"], "silver")

    def test_compound_selection_and_specialist_requests(self):
        products = {p["product_id"]: p for p in json.loads(CATALOGUE.read_bytes())}
        for enabled in ("0", "1"):
            with self.subTest(enabled=enabled), patch.dict(os.environ, {"PARTLENS_ENABLE_TICKETS": enabled}):
                self.state = Requirements()
                self.messages = [{"role": "assistant", "content": "Possible matches.",
                                  "requested_cards": [products["101"], products["SH001"]]}]
                reply, _ = self.send("The round one looks like mine. I'd like to go with that one")
                self.assertIn("SH001", reply)
                self.assertEqual(self.state.selected_product_id, "SH001")
                self.state.selected_product_id = None
                reply, _ = self.send("I want SH001. Can you create a ticket for a specialist to verify the compatibility?")
                self.assertEqual(self.state.selected_product_id, "SH001")
                self.assertIn("No ticket has been created", reply)
                user = self.messages[-2]
                if enabled == "1":
                    self.assertTrue(user["specialist_request"])
                else:
                    self.assertIn("Selected by customer: Round handheld shower head (SH001)", user["specialist_summary"])
                    self.assertNotIn("specialist_request", user)

    @requires_catalogue_images("data/images/202.jpg")
    def test_photo_choice_202_stays_selected_through_profile_and_specialist_followups(self):
        product = next(p for p in json.loads(CATALOGUE.read_bytes()) if p["product_id"] == "202")
        self.client = None
        with patch("app.search_image", return_value=[dict(product, visual_similarity=0.8)]):
            _, cards = self.send("", Path(product["image_path"]).read_bytes())
        self.assertEqual([p["product_id"] for p in cards], ["202"])
        self.assertIn("Verify fit for visually matched products", self.state.unresolved)
        reply, _ = self.send("202")
        self.assertIn("202", reply)
        for clarification in ("It is round.", "It is flat."):
            reply, cards = self.send(clarification)
            self.assertIn("(202)", reply)
            self.assertFalse(cards)
            self.assertNotIn("differs", reply)
        self.assertEqual(self.state.details["shape"], "round")
        self.assertEqual(self.state.details["profile"], "flat")
        self.assertIn("doesn’t confirm its profile", reply)
        reply, cards = self.send("It is square.")
        self.assertIn("square", reply)
        self.assertIn("the catalogue lists round", reply)
        self.assertFalse(cards)
        self.assertEqual(self.state.selected_product_id, "202")

        offer = {"role": "assistant", "content": "Would you like a specialist to check the fit?"}
        for answer in ("could you connect?", "yes please", "please connect me", "yes"):
            for enabled in ("0", "1"):
                with self.subTest(answer=answer, enabled=enabled), patch.dict(
                    os.environ, {"PARTLENS_ENABLE_TICKETS": enabled}
                ):
                    self.messages.append(offer)
                    reply, cards = self.send(answer)
                    self.assertIn("No ticket has been created", reply)
                    self.assertFalse(cards)
                    self.assertEqual(self.state.selected_product_id, "202")
                    user = self.messages[-2]
                    if enabled == "1":
                        self.assertTrue(user["specialist_request"])
                    else:
                        self.assertIn("(202)", user["specialist_summary"])
        self.messages.append({"role": "assistant", "content": "Does it leak while the water is running?"})
        self.send("yes")
        self.assertNotIn("specialist_request", self.messages[-2])
        self.assertNotIn("specialist_summary", self.messages[-2])

    def test_bare_measurement_waits_for_unit_and_is_reported_separately(self):
        self.state.details["category"] = "shower hose"
        self.state.measurement_field = "length"
        reply, _ = self.send("1.22")
        self.assertIn("What unit", reply)
        self.assertEqual(self.state.measurements, {})
        reply, _ = self.send("metres")
        self.assertIn("recorded", reply)
        self.assertEqual(self.state.measurements, {"length": 1220})
        self.assertEqual(self.state.measurement_inputs, {"length": "1.22 metres"})
        self.assertIsNone(self.state.pending_measurement)
        self.send("Please give me a summary.")
        summary = self.messages[-2]["specialist_summary"]
        self.assertIn("Customer-reported measurements: length: 1220 mm", summary)
        self.assertIn("Replacement requirements: Not recorded", summary)
        self.client.responses.parse.assert_not_called()

    def test_second_request_for_explanation_uses_a_different_example(self):
        self.send("Could you confirm whether this will fit my shower hose?")
        first, _ = self.send("What do you mean by the model?")
        second, _ = self.send("Could you explain in plain words?")
        self.assertIn("maker’s code", first)
        self.assertIn("mix of letters and numbers", second)
        reply, _ = self.send("No idea.")
        self.assertNotIn("model number?", reply)
        self.assertIn("model", self.state.unknown)

    def test_damaged_parts_have_category_specific_fallbacks(self):
        from conversation import Turn

        for prompt, expected in (
            ("My shower hose split and I want to replace it.", "How long"),
            ("The shower hose cover is torn. Can you help me find a replacement?", "How long"),
            ("I need a replacement for a broken basin waste.", "overflow"),
            ("My tap handle snapped. I need a replacement.", "make or model"),
            ("My bath tap is damaged. I want a replacement.", "How many holes"),
        ):
            with self.subTest(prompt=prompt):
                self.state = Requirements()
                self.messages = []
                self.client.responses.parse.return_value = SimpleNamespace(output_parsed=Turn(
                    findings=[], new_enquiry=False, ready=False, summary=None, reply="",
                    question_field=None, question=None, offer_photo=False,
                ))
                reply, _ = self.send(prompt)
                self.assertIn(expected, reply)
                self.assertEqual(reply.count("?"), 1)
                self.assertIn("problem", self.state.details)
                self.assertIn("outcome", self.state.details)

    @requires_catalogue_images("data/images/HS001.jpg.jpeg")
    def test_symptom_correction_measurement_selection_and_alternatives(self):
        self.state.details = {"category": "shower hose", "colour": "silver"}
        reply, _ = self.send("My shower head has weak spray.")
        self.assertIn("limescale", reply.casefold())
        reply, _ = self.send("Actually, the shower hose leaks at the connection.")
        self.assertNotIn("limescale", reply)
        self.assertIn("handset end or the wall end", reply)
        self.assertEqual(reply.count("?"), 1)
        self.assertIn("hose leaks", self.state.details["problem"])
        reply, _ = self.send("The shower hose leaks at the wall-end connection.")
        self.assertNotIn("handset end or the wall end", reply)
        self.assertIn("only while the shower is running", reply)

        hose = next(p for p in json.loads(CATALOGUE.read_bytes()) if p["product_id"] == "HS001")
        with patch("app.image_match_reply", return_value=("These look similar. Fit is unverified.", [hose])), patch(
            "app.rank_turn_cards", side_effect=lambda _, cards, state: cards
        ):
            _, cards = self.send("", Path(hose["image_path"]).read_bytes())
        record_selection(self.messages, cards[0], self.state, cards)
        reply, _ = self.send("Will it fit?")
        self.assertIn("HS001", reply)
        self.assertIn("doesn’t confirm thread compatibility", reply)
        reply, _ = self.send("I don't know")
        self.assertNotIn("model number", reply)
        reply, _ = self.send("How do I measure the connection?")
        self.assertIn("outer crests", reply)
        self.assertNotIn("spray face", reply)
        reply, _ = self.send("2.1 cm")
        self.assertIn("HS001", reply)
        self.assertEqual(self.state.measurements["thread_diameter"], 21)
        self.assertEqual(self.state.measurement_inputs["thread_diameter"], "2.1 cm")
        reply, _ = self.send("Actually, it is 20 mm across the thread")
        self.assertIn("HS001", reply)
        self.assertEqual(self.state.measurements["thread_diameter"], 20)
        self.assertIn("thread diameter: 20 mm", reply)
        self.assertIn("catalogue thread standard and size", reply)
        _, alternatives = self.send("Not that one, show alternatives")
        self.assertTrue(alternatives)
        self.assertNotIn("HS001", {card["product_id"] for card in alternatives})
        self.assertEqual(self.state.details["colour"], "silver")
        self.assertEqual(self.state.measurements["thread_diameter"], 20)
        self.assertTrue(all("20 mm" in card["measurement_notes"][0] for card in alternatives))

    def test_unknown_leak_and_generic_planner_fallback_ask_different_questions(self):
        reply, _ = self.send("Water is leaking from my ceramic shelf.")
        self.assertIn("can’t confirm", reply)
        self.assertNotIn("Source:", reply)
        with patch("app.gather", return_value=""):
            first, _ = self.send("Can you help?")
            second, _ = self.send("I'm not sure.")
        self.assertEqual(first.count("?"), 1)
        self.assertEqual(second.count("?"), 1)
        self.assertNotEqual(first, second)

    def test_connection_conversation_without_openai(self):
        self.client = None
        reply, _ = self.send("My handheld shower head is leaking where it connects to the hose.")
        self.assertIn("only while the shower is running", reply)
        self.assertNotIn("wall end?", reply)
        self.send("How can I measure the connection?")
        reply, _ = self.send("Can I use a ruler instead?")
        self.assertIn("approximate reading", reply)
        reply, _ = self.send("It measures approximately 21 mm.")
        self.assertIn("customer-reported", reply)
        self.assertFalse(self.state.measurements)
        reply, _ = self.send("Does that mean it will definitely fit?")
        self.assertIn("approximately 21 mm", reply)
        reply, cards = self.send("Can you explain it in plain language?")
        self.assertFalse(cards)
        self.assertNotIn("?", reply)

    def test_fit_followups_use_selected_product_and_previous_question(self):
        product = next(p for p in json.loads(CATALOGUE.read_bytes()) if p["product_id"] == "HS001")
        self.state.details = {"category": "shower hose", "colour": "silver"}
        self.state.measurements = {"thread_diameter": 21}
        self.state.measurement_inputs = {"thread_diameter": "2.1 cm"}
        record_selection(self.messages, product, self.state)
        fit, cards = self.send("Does this hose fit my shower?")
        self.assertFalse(cards)
        self.assertIn("HS001", fit)
        self.assertIn("customer-reported", fit)
        self.assertIn("Still unverified:", fit)
        clarification, cards = self.send("Could you clarify that?")
        self.assertFalse(cards)
        self.assertIn("maker’s code", clarification)
        self.assertNotIn("?", clarification)
        next_question, _ = self.send("I don't know")
        self.assertIn("thread size or standard marked", next_question)
        for text in ("How can I check?", "Why?", "How would I tell?"):
            reply, cards = self.send(text)
            self.assertFalse(cards)
            self.assertIn("Swagelok", reply)
            self.assertIn("HS001", reply)
        reply, cards = self.send("How can I verify whether another part fits?")
        self.assertFalse(cards)
        self.assertIn("Swagelok", reply)
        self.assertEqual(self.state.selected_product_id, "HS001")
        self.assertFalse(self.state.rejected_ids)
        _, cards = self.send("Could I see other options?")
        self.assertTrue(cards)
        self.assertNotIn("HS001", {card["product_id"] for card in cards})
        self.assertEqual(self.state.selected_product_id, "HS001")
        self.assertFalse(self.state.rejected_ids)

    def test_planner_repeated_field_is_replaced_with_one_missing_detail(self):
        from conversation import Turn

        self.state.details.update(category="shower hose", colour="silver")
        self.state.measurements["thread_size"] = "G 1/2"
        self.client.responses.parse.side_effect = [
            SimpleNamespace(output_parsed=Turn(
                findings=[], new_enquiry=False, ready=False, summary=None, reply="Thanks.",
                question_field="connection", question="What is the connection size?", offer_photo=False,
            )),
            SimpleNamespace(output_parsed=SimpleNamespace(
                question_field="model", question="Is there a model number on it?"
            )),
        ]
        reply, _ = self.send("It's the part I mentioned before.")
        self.assertIn("model number", reply)
        self.assertNotIn("connection size", reply)
        self.assertEqual(reply.count("?"), 1)
        explanation, _ = self.send("What does that mean?")
        self.assertIn("maker’s code", explanation)

    def test_selection_survives_corrections_but_clears_for_a_new_subject(self):
        from conversation import Finding, Turn

        product = next(p for p in json.loads(CATALOGUE.read_bytes()) if p["product_id"] == "HS001")
        record_selection(self.messages, product, self.state)
        self.client.responses.parse.side_effect = [
            SimpleNamespace(output_parsed=Turn(
                findings=[Finding(field="colour", value="silver")], new_enquiry=True, ready=False,
                summary=None, reply="I’ve recorded silver.", question_field=None, question=None, offer_photo=False,
            )),
            SimpleNamespace(output_parsed=Turn(
                findings=[Finding(field="category", value="basin waste")], new_enquiry=True, ready=False,
                summary=None, reply="I can help.", question_field="shape", question="Is it round?", offer_photo=False,
            )),
        ]
        self.send("Actually, the finish looks silver.")
        self.assertEqual(self.state.selected_product_id, "HS001")
        self.assertEqual(self.state.details["colour"], "silver")
        self.send("Different enquiry: I need a basin waste.")
        self.assertIsNone(self.state.selected_product_id)
        self.assertIsNone(self.state.selected_category)
        self.assertEqual(self.state.details["category"], "basin waste")

    def test_explicit_catalogue_request_uses_collected_details(self):
        from conversation import Finding, Turn

        def plan(*findings, question_field, question):
            return SimpleNamespace(output_parsed=Turn(
                findings=[Finding(field=key, value=value) for key, value in findings],
                new_enquiry=False, ready=False, summary=None, reply="Thanks.",
                question_field=question_field, question=question, offer_photo=False,
            ))

        self.client.responses.parse.side_effect = [
            plan(("category", "shower head"), ("type", "handheld"), ("finish", "chrome"),
                 question_field="dimensions", question="What is the thread diameter?"),
            plan(question_field="shape", question="What shape is the spray face?"),
        ]
        self.send("I need a chrome handheld shower head.")
        self.send("The connection is approximately 21 mm.")
        reply, cards = self.send(
            "My current shower head is also round. Can you show me the closest matching products from your catalogue?"
        )
        self.assertEqual(self.client.responses.parse.call_count, 2)
        self.assertNotIn("?", reply)
        self.assertIn("potential matches", reply)
        self.assertEqual(len(cards), 3)
        for card in cards:
            self.assertEqual(card["category"], "handheld shower head")
            self.assertEqual(card["attributes"]["shape"], "round")
            self.assertIn("doesn’t confirm finish", card["match_notes"])
            self.assertIn("approximately 21 mm", card["measurement_notes"][-1])
        self.assertEqual(self.state.details["finish"], "chrome")
        self.assertNotIn("thread_diameter", self.state.measurements)
        with patch("app.gather", return_value="I can't provide product recommendations or access catalogues directly."):
            reply, cards = self.send("Could you help with this?")
        self.assertNotIn("can't provide", reply)
        self.assertEqual(len(cards), 3)

    def test_chrome_remains_unknown_and_model_cannot_fake_ticket_creation(self):
        record_finding(self.state, "colour", "silver")
        record_finding(self.state, "colour", "chrome")
        self.state.details.update(category="handheld shower head")
        self.assertEqual(self.state.details["colour"], "silver")
        self.assertEqual(self.state.details["finish"], "chrome")
        result = check_catalogue(self.state.details)
        self.assertEqual(result.kind, "partial match")
        self.assertIn("doesn’t confirm finish", result.message)
        for enabled in ("0", "1"):
            with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {
                "PARTLENS_ENABLE_TICKETS": enabled, "PARTLENS_DATA_DIR": directory
            }), patch("app.gather", return_value="I've forwarded your enquiry. Reference: PL-1234."):
                reply, _ = self.send("Please go ahead.")
                self.assertNotIn("PL-1234", reply)
                self.assertIn("disabled" if enabled == "0" else "No ticket has been created", reply)
                self.assertFalse((Path(directory) / "tickets.sqlite3").exists())

    @requires_catalogue_images("data/images/101.jpg")
    def test_ticket_form_uses_session_evidence_and_demands_final_consent(self):
        from streamlit.testing.v1 import AppTest
        photo = Path("data/images/101.jpg").read_bytes()
        messages = [
            {"role": "user", "content": "Check my selected rain head.", "photo": photo},
            {"role": "assistant", "content": "Measure the thread.\n\nSource: Swagelok thread identification guide"},
        ]
        state = Requirements(selected_product_id="101", details={"category": "fixed shower head"},
                             measurements={"thread_diameter": 21},
                             measurement_inputs={"thread_diameter": "2.1 cm"},
                             unresolved={"Confirm the thread standard", "Confirm model and connection specification"})
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {
            "PARTLENS_ENABLE_TICKETS": "1", "PARTLENS_DATA_DIR": directory
        }):
            app = AppTest.from_file("app.py")
            app.session_state["messages"] = messages
            app.session_state["requirements"] = state
            app.run()
            def click(label):
                next(button for button in app.button if button.label == label).click().run()
            click("Request specialist review")
            click("Continue to ticket form")
            app.text_input[0].set_value("Fictional Customer")
            app.text_input[1].set_value("demo@example.com")
            click("Submit for review")
            self.assertFalse(app.success)
            self.assertEqual(list_tickets(database()), [])
            app.text_input[0].set_value("Fictional Customer")
            app.text_input[1].set_value("demo@example.com")
            next(box for box in app.checkbox if box.label.startswith("I confirm")).check()
            click("Submit for review")
            self.assertIn("PL-0001", app.success[0].value)
            rerun = AppTest.from_file("app.py")
            rerun.session_state["ticket_reference"] = app.session_state["ticket_reference"]
            rerun.session_state["messages"] = messages
            rerun.run()
            self.assertIn("PL-0001", rerun.success[0].value)
            self.assertEqual(len(list_tickets(database())), 1)
            row = load_ticket(database(), 1)
            self.assertIsNone(row["photo"])
            details = json.loads(row["details"])
            self.assertEqual(details["selected_product"]["product_id"], "101")
            self.assertEqual(details["measurement_inputs"]["thread_diameter"], "2.1 cm")
            self.assertIn("Confirm the thread standard", details["unresolved"])
            self.assertIn("Swagelok thread identification guide", details["sources"])
            self.assertFalse(any(button.label == "Request specialist review" for button in app.button))

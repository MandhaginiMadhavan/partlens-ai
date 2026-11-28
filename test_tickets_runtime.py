import os
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from runtime import storage_dir
from retrieval import CATALOGUE
from serve import streamlit_args
from tickets import database, list_tickets, load_ticket, save_ticket, update_ticket


class TicketRuntimeTests(unittest.TestCase):
    def test_consent_validation_idempotence_and_staff_update(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "tickets.sqlite3"
            args = dict(request_id="demo", name="Fictional Customer", email="test@example.com",
                        details={"measurements": {"diameter": 21}}, photo=b"test attachment")
            with self.assertRaises(ValueError):
                save_ticket(path, **args, consent=False)
            with self.assertRaises(ValueError):
                save_ticket(path, **{**args, "email": "invalid"}, consent=True)
            self.assertEqual(save_ticket(path, **args, consent=True), "PL-0001")
            self.assertEqual(save_ticket(path, **args, consent=True, photo_consent=True), "PL-0001")
            self.assertIsNone(load_ticket(path, 1)["photo"])
            self.assertEqual(save_ticket(path, **{**args, "request_id": "second"},
                                         consent=True, photo_consent=True), "PL-0002")
            self.assertEqual(load_ticket(path, 2)["photo"], b"test attachment")
            update_ticket(path, 1, "Verified", "Compared fixture and replacement specification.")
            self.assertEqual(list_tickets(path, "Verified")[0]["id"], 1)
            self.assertIn("Compared fixture", load_ticket(path, 1)["staff_notes"])

    def test_railway_port_and_volume(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {
            "PORT": "9010", "PARTLENS_DATA_DIR": "", "RAILWAY_VOLUME_MOUNT_PATH": folder,
            "RAILWAY_ENVIRONMENT_ID": "test",
        }):
            self.assertEqual(storage_dir(), Path(folder).resolve())
            self.assertEqual(database(), Path(folder).resolve() / "tickets.sqlite3")
            args = streamlit_args()
            self.assertEqual(args[args.index("--server.port") + 1], "9010")
            self.assertEqual(args[args.index("--server.address") + 1], "0.0.0.0")
            with patch.dict(os.environ, {"RAILWAY_VOLUME_MOUNT_PATH": ""}):
                with self.assertRaises(OSError):
                    database()

    def test_customer_form_and_staff_dashboard(self):
        from streamlit.testing.v1 import AppTest
        from streamlit.testing.v1.element_tree import ChatInput
        from streamlit.proto.WidgetStates_pb2 import WidgetState
        import streamlit as st
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {
            "PARTLENS_DATA_DIR": folder, "PARTLENS_ENABLE_TICKETS": "1",
            "RAILWAY_ENVIRONMENT_ID": "", "RAILWAY_PROJECT_ID": "", "OPENAI_API_KEY": "",
        }):
            app = AppTest.from_file("app.py", default_timeout=10)
            product = next(item for item in json.loads(CATALOGUE.read_bytes()) if item["product_id"] == "SH001")
            app.session_state["messages"] = [{"role": "assistant", "content": "Possible match.",
                                              "requested_cards": [product]}]
            app.run()
            def click(label):
                next(b for b in app.button if b.label == label).click().run()
            def chat_state(widget):
                state = WidgetState(id=widget.id)
                if widget._value is not None:
                    state.chat_input_value.data = widget._value
                return state
            with patch.object(ChatInput, "_widget_state", property(chat_state)):
                app.chat_input[0].set_value("Can a specialist review this?").run()
                self.assertTrue(app.text_input)
                app.chat_input[0].set_value("My shower head has a 21 mm connection.").run()
                app.chat_input[0].set_value("I want SH001. Can you create a ticket for a specialist to verify the compatibility?").run()
                app.chat_input[0].set_value("Will it fit my shower hose?").run()
                self.assertTrue(app.text_input)
                self.assertFalse((Path(folder) / "tickets.sqlite3").exists())
                self.assertEqual(app.session_state["requirements"].selected_product_id, "SH001")
            app.text_input[0].set_value("Fictional Customer")
            app.text_input[1].set_value("test@example.com")
            click("Submit for review")
            self.assertFalse(app.success)
            self.assertFalse((Path(folder) / "tickets.sqlite3").exists())
            app.checkbox[0].check()
            click("Submit for review")
            self.assertFalse(app.exception)
            self.assertIn("PL-0001", app.success[0].value)
            self.assertEqual(len(list_tickets(database())), 1)
            evidence = json.loads(load_ticket(database(), 1)["details"])
            self.assertEqual(evidence["selected_product"]["product_id"], "SH001")
            self.assertEqual(evidence["measurements"]["connection_diameter"], 21)
            self.assertIn("21 mm", evidence["measurement_inputs"]["connection_diameter"])
            self.assertIn("Customer: Will it fit my shower hose?", evidence["conversation_summary"])
            self.assertTrue(any(turn.startswith("PartLens: I can’t verify fit")
                                for turn in evidence["conversation_summary"]))
            self.assertIn("Verify fit for the selected product", evidence["unresolved"])
            self.assertIn("SH001", evidence["handover_summary"])
            self.assertIn("connection diameter: 21 mm", evidence["handover_summary"])
            resumed = AppTest.from_file("app.py", default_timeout=10)
            for key in ("messages", "requirements", "ticket_reference"):
                resumed.session_state[key] = app.session_state[key]
            resumed.run()
            with patch.object(ChatInput, "_widget_state", property(chat_state)):
                resumed.chat_input[0].set_value("Can I have a specialist review?").run()
            self.assertIn("already saved", resumed.session_state["messages"][-1]["content"])
            self.assertEqual(len(list_tickets(database())), 1)
            original = st.get_option
            with patch("streamlit.get_option", side_effect=lambda key: (
                "127.0.0.1" if key == "server.address" else original(key)
            )):
                staff = AppTest.from_file("staff.py").run()
                self.assertFalse(staff.exception)
                staff.selectbox[2].select("Under review")
                staff.text_area[0].set_value("Checking fixture markings.")
                staff.button[0].click().run()
                self.assertFalse(staff.exception)
            self.assertEqual(load_ticket(database(), 1)["status"], "Under review")

    def test_hosted_staff_dashboard_does_not_open_database(self):
        from streamlit.testing.v1 import AppTest

        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {
            "PARTLENS_DATA_DIR": folder, "PARTLENS_ENABLE_TICKETS": "1", "RAILWAY_ENVIRONMENT_ID": "test",
        }):
            staff = AppTest.from_file("staff.py").run()
            self.assertFalse(staff.exception)
            self.assertTrue(any("local loopback" in item.value for item in staff.info))
            self.assertFalse((Path(folder) / "tickets.sqlite3").exists())

    def test_specialist_button_visibility_and_disabled_summary(self):
        from streamlit.testing.v1 import AppTest
        from streamlit.testing.v1.element_tree import ChatInput
        from streamlit.proto.WidgetStates_pb2 import WidgetState
        from conversation import Requirements

        def chat_state(widget):
            state = WidgetState(id=widget.id)
            if widget._value is not None:
                state.chat_input_value.data = widget._value
            return state

        def buttons(app):
            return [button for button in app.button if button.label == "Request specialist review"]

        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {
            "PARTLENS_ENABLE_TICKETS": "0", "PARTLENS_DATA_DIR": folder, "OPENAI_API_KEY": "",
        }), patch.object(ChatInput, "_widget_state", property(chat_state)):
            app = AppTest.from_file("app.py", default_timeout=10).run()
            self.assertFalse(buttons(app))
            app.chat_input[0].set_value("My shower head is leaking.").run()
            self.assertFalse(buttons(app))
            app.chat_input[0].set_value("Will it fit my hose?").run()
            self.assertEqual(len(buttons(app)), 1)
            buttons(app)[0].click().run()
            self.assertTrue(any("Specialist handover" in block.value for block in app.code))
            self.assertFalse(buttons(app))
            self.assertFalse((Path(folder) / "tickets.sqlite3").exists())

            no_match = AppTest.from_file("app.py", default_timeout=10)
            no_match.session_state["requirements"] = Requirements(details={
                "category": "handheld shower head", "shape": "triangular", "colour": "purple",
            })
            no_match.run()
            no_match.chat_input[0].set_value("Do you have an exact match?").run()
            self.assertEqual(len(buttons(no_match)), 1)

            asked = AppTest.from_file("app.py", default_timeout=10).run()
            asked.chat_input[0].set_value("Can a specialist check the fitting?").run()
            self.assertTrue(asked.code)
            self.assertFalse(buttons(asked))

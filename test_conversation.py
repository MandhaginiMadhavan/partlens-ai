import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from conversation import Finding, Requirements, Turn, gather


class ConversationTests(unittest.TestCase):
    def test_handheld_alone_does_not_complete_shower_enquiry(self):
        client = Mock()
        client.responses.parse.side_effect = [SimpleNamespace(output_parsed=Turn(
            findings=[Finding(field="type", value="handheld")], new_enquiry=False,
            ready=True, summary="You need a handheld shower head.", reply="Thanks.",
            question_field=None, question=None, offer_photo=False,
        )), SimpleNamespace(output_parsed=None)]
        state = Requirements(details={"category": "shower head"})
        reply = gather(client, "gpt-4o-mini", [{"role": "user", "content": "Handheld."}], state)
        self.assertEqual(reply, "Thanks.")
        self.assertFalse(state.summary_sent)

    def test_shower_head_unknown_then_summary(self):
        client = Mock()
        state = Requirements()
        history = []

        def send(text, **changes):
            history.append({"role": "user", "content": text})
            turn = dict(findings=[], new_enquiry=False, ready=False, summary=None,
                        reply="Thanks.", question_field=None, question=None, offer_photo=False)
            client.responses.parse.side_effect = None
            client.responses.parse.return_value = SimpleNamespace(output_parsed=Turn(**(turn | changes)))
            reply = gather(client, "gpt-4o-mini", history, state)
            history.append({"role": "assistant", "content": reply})
            return reply

        first = send("Need a replacment for my showr hed",
                     findings=[Finding(field="category", value="shower head")],
                     question_field="type", question="Is it handheld or fixed?")
        self.assertEqual(first.count("?"), 1)
        self.assertEqual(state.details["category"], "shower head")
        second = send("I don't know", offer_photo=True,
                      question_field="type", question="Is it handheld or fixed?")
        self.assertNotIn("handheld or fixed", second)
        self.assertIn("type", state.unknown)
        self.assertTrue(state.offer_photo)
        final = send("It is round and silver and sits at the end of a hose.",
                     findings=[Finding(field="shape", value="round"),
                               Finding(field="colour", value="silver"),
                               Finding(field="type", value="handheld")],
                     ready=True, summary="You need a round, silver handheld shower head.")
        self.assertIn("round, silver handheld shower head", final)
        self.assertNotIn("?", final)
        self.assertNotIn("type", state.unknown)
        self.assertEqual(state.details["colour"], "silver")
        self.assertIn("Fit still needs to be verified", final)
        calls_before = client.responses.parse.call_count
        history.append({"role": "user", "content": "yes"})
        self.assertEqual(gather(client, "gpt-4o-mini", history, state), "Thanks for confirming.")
        self.assertEqual(client.responses.parse.call_count, calls_before)
        client.embeddings.create.assert_not_called()

    def test_unknown_follows_up_on_different_attribute(self):
        client = Mock()
        state = Requirements(details={"category": "shower head", "type": "handheld"},
                             asked={"shape"}, last_question="shape")
        base = Turn(findings=[], new_enquiry=False, ready=False, summary=None, reply="No problem.",
                    question_field=None, question=None, offer_photo=False)
        client.responses.parse.side_effect = [
            SimpleNamespace(output_parsed=base),
            SimpleNamespace(output_parsed=base.model_copy(update={
                "question_field": "spray_adjustment", "question": "Does it have an adjustable spray?"
            })),
        ]
        reply = gather(client, "gpt-4o-mini", [{"role": "user", "content": "I don't know"}], state)
        self.assertIn("adjustable spray?", reply)
        self.assertIn("shape", state.unknown)
        self.assertEqual(state.last_question, "spray_adjustment")

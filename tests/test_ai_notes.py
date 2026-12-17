import unittest
from types import SimpleNamespace
from unittest import mock

from fastapi import HTTPException

import server


class FakeResponses:
    def __init__(self, output_text):
        self.request = None
        self.output_text = output_text

    def create(self, **kwargs):
        self.request = kwargs
        return SimpleNamespace(output_text=self.output_text)


class AiNoteTests(unittest.TestCase):
    def test_question_prompt_includes_selection_context_and_question(self):
        fake_client = SimpleNamespace(responses=FakeResponses("  It means the hero gives up.  "))
        with mock.patch.object(server, "openai_client", fake_client):
            answer = server.answer_ai_note_question(
                "He threw in the towel.",
                "What does this idiom mean?",
                "After many rounds, he threw in the towel.",
            )

        self.assertEqual(answer, "It means the hero gives up.")
        user_message = fake_client.responses.request["input"][1]["content"]
        self.assertIn("Selected passage:\nHe threw in the towel.", user_message)
        self.assertIn("Question:\nWhat does this idiom mean?", user_message)
        self.assertIn("Surrounding context:\nAfter many rounds", user_message)
        self.assertEqual(fake_client.responses.request["input"][0]["content"], server.AI_NOTE_SYSTEM_PROMPT)

    def test_follow_up_includes_passage_and_ordered_conversation(self):
        client = SimpleNamespace(responses=FakeResponses("A third answer."))
        history = [
            {"question": "What happened?", "answer": "He left."},
            {"question": "Why?", "answer": "He was afraid."},
        ]
        with mock.patch.object(server, "openai_client", client):
            server.answer_ai_note_question("He ran.", "Of what?", "The storm began.", history)
        messages = client.responses.request["input"]
        self.assertEqual([m["role"] for m in messages],
                         ["system", "user", "assistant", "user", "assistant", "user"])
        self.assertIn("The storm began.", messages[1]["content"])
        self.assertIn("He ran.", messages[1]["content"])
        self.assertIn("What happened?", messages[1]["content"])
        self.assertEqual([m["content"] for m in messages[2:]],
                         ["He left.", "Question:\nWhy?", "He was afraid.", "Question:\nOf what?"])

    def test_follow_up_requires_a_question(self):
        with self.assertRaises(HTTPException) as raised:
            server.follow_up_ai_note(1, server.AiNoteFollowUp(question="  "))
        self.assertEqual(raised.exception.status_code, 400)

    def test_question_returns_empty_without_openai_client(self):
        with mock.patch.object(server, "openai_client", None):
            self.assertEqual(server.answer_ai_note_question("text", "why?", ""), "")

    def test_create_ai_note_requires_openai_key(self):
        payload = server.AiNoteCreate(
            book_id="demo_data", chapter_index=0, page_number=1, selected_text="text", question="why?"
        )
        with mock.patch.object(server, "ensure_ai_notes_table", return_value=True), \
                mock.patch.object(server, "openai_client", None):
            with self.assertRaises(HTTPException) as raised:
                server.create_ai_note(payload)
        self.assertEqual(raised.exception.status_code, 503)


if __name__ == "__main__":
    unittest.main()

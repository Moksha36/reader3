import unittest
from unittest.mock import MagicMock, patch

from fastapi import HTTPException

import server
from tests.test_vocabulary_explanations import FakeOpenAIClient, DETAILED_EXPLANATION


class FlashcardReplyTests(unittest.TestCase):
    def setUp(self):
        self.client = FakeOpenAIClient("That usage is natural.")
        connection = MagicMock()
        self.db = connection.return_value.__enter__.return_value
        patches = [
            patch.object(server, "ensure_new_words_table", return_value=True),
            patch.object(server, "get_db_connection", connection),
            patch.object(server, "openai_client", self.client),
        ]
        for item in patches:
            item.start()
            self.addCleanup(item.stop)

    def test_reply_uses_card_and_recent_discussion(self):
        history = [{"question": "What does this mean?", "answer": "A typical case."}]
        self.db.execute.return_value.fetchone.side_effect = [
            ("example", "An example of courage.", DETAILED_EXPLANATION, history),
            (history + [{"question": "Does that sound natural?", "answer": "That usage is natural."}],),
        ]
        result = server.reply_to_vocabulary_note(12, server.VocabularyNoteUpdate(note="Does that sound natural?"))
        messages = self.client.responses.request["input"]
        self.assertIn("An example of courage.", messages[0]["content"])
        self.assertIn(server.extract_context_meaning(DETAILED_EXPLANATION), messages[0]["content"])
        self.assertEqual(messages[-2], {"role": "assistant", "content": "A typical case."})
        self.assertEqual(messages[-1]["content"], "Does that sound natural?")
        self.assertEqual(result["replies"][-1]["answer"], "That usage is natural.")
        self.assertEqual(self.db.execute.call_args.args[1][1:], (12, 1))

    def test_empty_submission_never_calls_ai(self):
        with self.assertRaises(HTTPException) as exc:
            server.reply_to_vocabulary_note(12, server.VocabularyNoteUpdate(note="  "))
        self.assertEqual(exc.exception.status_code, 400)
        self.assertIsNone(self.client.responses.request)

    def test_empty_answer_does_not_change_card(self):
        self.client.responses.output_text = ""
        self.db.execute.return_value.fetchone.return_value = ("example", "An example.", "", [])
        with self.assertRaises(HTTPException) as exc:
            server.reply_to_vocabulary_note(12, server.VocabularyNoteUpdate(note="Why?"))
        self.assertEqual(exc.exception.status_code, 502)
        self.assertEqual(self.db.execute.call_count, 1)

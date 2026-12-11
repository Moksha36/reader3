import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

import server


class ConceptReviewTests(unittest.TestCase):
    def test_unknown_page_cannot_create_a_concept(self):
        with patch.object(server, "paginate_book_cached", return_value={"pages": [{}]}):
            response = TestClient(server.app).post("/api/concepts", json={
                "book_id": "sample_data",
                "page_number": 2,
                "passage": "A concept from a page that does not exist.",
            })
        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.json()["detail"], "Page not found")

    def test_review_card_escapes_passage_and_links_to_source_page(self):
        template = server.templates.env.get_template("concepts.html")
        rendered = template.render(concepts=[{
            "passage": "A < B and B < C.",
            "book_title": "Sample Book",
            "page_label": "Page 4",
            "source_url": "/read/sample_data?page=4",
        }])
        self.assertIn("A &lt; B and B &lt; C.", rendered)
        self.assertIn('href="/read/sample_data?page=4"', rendered)

    def test_ai_note_card_preserves_the_question_and_answer(self):
        template = server.templates.env.get_template("concepts.html")
        rendered = template.render(concepts=[{
            "passage": "A selected passage.",
            "book_title": "Sample Book",
            "page_label": "Section 4",
            "question": "Why does a < b here?",
            "answer": "Because b > a.",
            "source_url": "/read/sample_data?page=4",
        }])
        self.assertIn("AI Note", rendered)
        self.assertIn("A selected passage.", rendered)
        self.assertIn("Why does a &lt; b here?", rendered)
        self.assertIn("Because b &gt; a.", rendered)

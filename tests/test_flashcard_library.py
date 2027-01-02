import unittest
from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit
from uuid import UUID

from bs4 import BeautifulSoup
from fastapi.testclient import TestClient

import server
from tests.test_vocabulary_explanations import DETAILED_EXPLANATION


class FlashcardLibraryTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(server.app)
        self.patch_server("ensure_new_words_table", return_value=True)
        self.query = self.patch_server("get_db_connection").return_value.__enter__.return_value.execute
        self.query.return_value.fetchone.return_value = (0, 0, 0, 0)
        self.ai = self.patch_server("openai_client").responses
        self.patch_server("list_books_index", return_value={
            "test_data": {"title": "Field notes", "author": "Writer"},
            "empty_data": {"title": "A new book", "author": "Writer"},
        })
        self.entry = {"word": "bank", "meaning": "land beside a river", "sentence": "The canoe hit the bank."}

    def patch_server(self, name, **kwargs):
        mock = patch.object(server, name, **kwargs)
        self.addCleanup(mock.stop)
        return mock.start()

    def test_library_links_to_import_and_book_decks(self):
        with patch.object(server, "load_book_cached", return_value=None):
            library = BeautifulSoup(self.client.get("/").text, "html.parser")
        self.assertEqual(library.select_one('a[href="/flashcards"]').text, "Flashcards")
        self.query.return_value.fetchall.return_value = [("test_data", 45), ("imported", 2)]
        self.query.return_value.fetchone.return_value = (47, 0, 3, 1)
        page = BeautifulSoup(self.client.get("/flashcards").text, "html.parser")
        menu = page.select_one('#shuffleForm')
        self.assertEqual(menu["action"], "/vocabulary/flashcards/shuffle")
        self.assertIsNone(menu.select_one('[name="book_id"]'))
        self.assertTrue(menu.select_one('[value="unfamiliar"]').has_attr("disabled"))
        self.assertEqual(menu.select_one('[value="familiar"] .shuffle-count').text, "3 cards")
        self.assertEqual(menu.select_one('[value="memorized"] .shuffle-count').text, "1 card")
        self.assertIsNotNone(page.select_one("#analyze textarea"))
        self.assertIn(f"Up to {server.IMPORT_TEXT_LIMIT:,} characters", page.text)
        self.assertEqual(int(page.select_one('[name="meaning"]')["maxlength"]), server.IMPORT_MEANING_LIMIT)
        self.assertEqual(page.select_one("#total-count").text, "47")
        self.assertEqual(page.select_one("#imported-count").text, "2")
        self.assertEqual([d["data-book"] for d in page.select("details")], ["test_data", "empty_data"])
        self.assertEqual(page.select_one("details a")["href"], "/vocabulary/flashcards?book_id=test_data")
        self.assertIsNotNone(page.select_one('a[href="/read/empty_data"]'))

    def test_book_words_follow_review_order_and_keep_all_occurrences(self):
        self.query.return_value.fetchall.return_value = [("bank",), ("bend",), ("bank",)]
        result = self.client.get("/api/flashcards/books/test_data").json()
        self.assertEqual(result, {"words": ["bank", "bend", "bank"], "batch_size": server.FLASHCARD_BATCH_SIZE})
        sql, params = self.query.call_args.args
        self.assertIn("WHERE book_id = %s", sql)
        self.assertIn(server.flashcard_order(False), sql)
        self.assertNotIn("LIMIT", sql)
        self.assertEqual(params, ("test_data",))

    def test_deck_remains_available_when_its_book_file_is_missing(self):
        self.query.return_value.fetchall.return_value = [("old_title_data", 1)]
        page = BeautifulSoup(self.client.get("/flashcards").text, "html.parser")
        self.assertEqual(page.select_one("details .title").text, "Old Title")
        self.query.return_value.fetchone.return_value = (1, 0, 0, 1)
        self.query.return_value.fetchall.return_value = [
            (8, "old_title_data", 0, "bend", "A bend.", "", "memorized", "", [])
        ]
        deck = BeautifulSoup(self.client.get(page.select_one("details a")["href"]).text, "html.parser")
        self.assertEqual(deck.select_one(".word").text, "bend")
        self.assertEqual(deck.select_one(".flashcard")["data-rating"], "memorized")
        self.assertIsNone(deck.select_one('a[href^="/read/"]'))
        self.query.return_value.fetchone.return_value = (0, 0, 0, 0)
        self.query.return_value.fetchall.return_value = []
        self.assertEqual(self.client.get("/vocabulary/flashcards?book_id=unknown").status_code, 404)

    def test_analyze_mixed_paste_keeps_distinct_senses_and_does_not_save(self):
        phrase = {"word": "wind up", "meaning": "", "sentence": "How did we wind up here?"}
        other = {"word": "bank", "meaning": "financial institution", "sentence": "I work at a bank."}
        text = "wind up\nbank — land beside a river\nbank — financial institution\nwind up"
        self.ai.parse.return_value.output_parsed = server.ImportAnalysis(entries=[phrase, self.entry, other, phrase])
        result = self.client.post("/api/flashcards/analyze", json={"text": text})
        self.assertEqual(result.json()["entries"], [phrase, self.entry, other])
        request = self.ai.parse.call_args.kwargs
        self.assertEqual(request["input"], text)
        self.assertIn("verbatim", request["instructions"])
        self.assertIn("empty string", request["instructions"])
        self.query.assert_not_called()

    def test_analysis_rejects_empty_input_and_invented_meanings(self):
        for text in ["  ", "x" * (server.IMPORT_TEXT_LIMIT + 1)]:
            result = self.client.post("/api/flashcards/analyze", json={"text": text})
            self.assertEqual(result.status_code, 400)
        self.ai.parse.assert_not_called()
        self.ai.parse.return_value.output_parsed = server.ImportAnalysis(entries=[self.entry])
        result = self.client.post("/api/flashcards/analyze", json={"text": "bank"})
        self.assertEqual(result.status_code, 502)
        self.query.assert_not_called()

    def test_bulk_analysis_limits_request_sizes_and_preserves_every_word_in_order(self):
        words = [f"vocabulary{i}" for i in range(2500)]
        text = "\n".join(words + [words[0].upper()])
        self.assertGreater(len(text), 12_000)

        def analyze(input, **kwargs):
            terms = input.splitlines()
            self.assertLessEqual(len(terms), server.IMPORT_BATCH_SIZE)
            self.assertLessEqual(len(input), server.IMPORT_BATCH_CHARS)
            return SimpleNamespace(output_parsed=server.ImportAnalysis(entries=[
                server.ImportEntry(word=word, meaning="", sentence=f"I read {word}.")
                for word in reversed(terms)
            ]))

        self.ai.parse.side_effect = analyze
        response = self.client.post("/api/flashcards/analyze", json={"text": text})
        self.assertEqual(response.status_code, 200)
        self.assertGreater(self.ai.parse.call_count, 1)
        self.assertEqual([entry["word"] for entry in response.json()["entries"]], words)
        self.query.assert_not_called()

    def test_browser_can_analyze_long_single_line_lists_in_independent_batches(self):
        words = [f"vocabulary{i}" for i in range(2001)]
        for separator in [", ", " ", "\t", "; "]:
            response = self.client.post("/api/flashcards/analyze?split=true", json={"text": separator.join(words)})
            batches = response.json()["batches"]
            self.assertGreater(len(batches), 1)
            self.assertEqual("\n".join(batches).splitlines(), words)
        self.ai.parse.assert_not_called()

    def test_large_mixed_paste_keeps_phrases_and_original_explanations_together(self):
        lines = ["wind up — to finish, conclude or end", "bank\tshore", "take in", "vivid"] * 2000
        batches = server.vocabulary_batches("\n".join(lines))
        self.assertEqual("\n".join(batches).splitlines(), lines)
        self.assertTrue(all(len(batch) <= server.IMPORT_BATCH_CHARS for batch in batches))

    def test_omitted_word_is_reported_instead_of_silently_lost(self):
        self.ai.parse.return_value.output_parsed = server.ImportAnalysis(entries=[
            server.ImportEntry(word="vivid", meaning="", sentence="I had a vivid dream.")
        ])
        result = self.client.post("/api/flashcards/analyze", json={"text": "vivid\nnoticeable"})
        self.assertEqual(result.status_code, 502)
        self.assertIn("skipped", result.json()["detail"])

    def test_import_uses_current_template_and_supplied_meaning_when_present(self):
        self.query.return_value.fetchone.return_value = None
        self.query.return_value.rowcount = 1
        self.ai.create.return_value.output_text = DETAILED_EXPLANATION
        for meaning in ("", self.entry["meaning"]):
            with self.subTest(meaning=meaning):
                response = self.client.post("/api/flashcards/import", json={**self.entry, "meaning": meaning})
                self.assertEqual(response.json(), {"saved": True})
                system, prompt = self.ai.create.call_args.kwargs["input"]
                self.assertIn(server.VOCABULARY_EXPLANATION_SYSTEM_PROMPT, system["content"])
                self.assertIn(self.entry["sentence"], prompt["content"])
                if meaning:
                    self.assertIn("Original meaning: " + meaning, prompt["content"])
                    self.assertIn("intended sense", system["content"])
                else:
                    self.assertNotIn("Original meaning", prompt["content"])
                sql, values = self.query.call_args.args
                self.assertIn("INSERT INTO new_words", sql)
                self.assertEqual(values, ("imported", "bank", "bank", self.entry["sentence"],
                                          DETAILED_EXPLANATION.strip(), meaning))

    def test_duplicate_and_incomplete_generation_never_insert(self):
        self.query.return_value.fetchone.return_value = (1,)
        result = self.client.post("/api/flashcards/import", json=self.entry)
        self.assertEqual(result.json(), {"saved": False})
        self.ai.create.assert_not_called()
        self.query.return_value.fetchone.return_value = None
        self.ai.create.return_value.output_text = "incomplete"
        result = self.client.post("/api/flashcards/import", json=self.entry)
        self.assertEqual(result.status_code, 502)
        self.assertEqual(self.query.call_count, 2)
        for call in self.query.call_args_list:
            self.assertTrue(call.args[0].strip().startswith("SELECT"))

    def test_rating_saves_recognition_and_recall_then_advances(self):
        destination = "/vocabulary/flashcards?book_id=imported&batch=2&reverse=true"
        with patch.object(server, "get_db_connection") as db:
            execute = db.return_value.__enter__.return_value.cursor.return_value.__enter__.return_value.execute
            for rating, flags in [("unfamiliar", (False, False)), ("familiar", (True, False)),
                                  ("memorized", (True, True))]:
                response = self.client.post("/vocabulary/toggle", data={
                    "word_id": 12, "rating": rating, "return_to": destination,
                }, follow_redirects=False)
                self.assertEqual(response.status_code, 303)
                self.assertEqual(response.headers["location"], destination)
                self.assertEqual(execute.call_args.args[1], (*flags, 12))
            invalid = self.client.post("/vocabulary/toggle", data={"word_id": 12, "rating": "unknown"})
            self.assertEqual(invalid.status_code, 422)
            self.assertEqual(execute.call_count, 3)

    def test_shuffling_starts_a_fresh_session_and_only_accepts_rated_levels(self):
        tokens = set()
        for level in ("unfamiliar", "familiar", "memorized", "familiar"):
            result = self.client.post("/vocabulary/flashcards/shuffle", data={
                "rating": level, "book_id": "imported", "reverse": "true",
            }, follow_redirects=False)
            self.assertEqual(result.status_code, 303)
            url = urlsplit(result.headers["location"])
            self.assertEqual(url.path, "/vocabulary/flashcards")
            params = parse_qs(url.query)
            self.assertEqual(params["book_id"], ["imported"])
            self.assertEqual(params["reverse"], ["true"])
            token = UUID(params["shuffle"][0])
            tokens.add(token)
            sql, args = self.query.call_args.args
            self.assertIn("ORDER BY random()", sql)
            self.assertEqual(args[:3], (token, "imported", level))
        self.assertEqual(len(tokens), 4)
        self.query.reset_mock()
        result = self.client.post("/vocabulary/flashcards/shuffle", data={"rating": "unrated"})
        self.assertEqual(result.status_code, 422)
        self.query.assert_not_called()

    def test_shuffled_search_and_batch_links_follow_the_same_snapshot_after_rerating(self):
        token = "9d93c4e4-2dd6-4bc0-afc8-9b0437729880"
        scope = {"book_id": "imported", "reverse": "true", "shuffle": token}
        self.query.return_value.fetchone.side_effect = [(92, 4, 60, 7), (81, "familiar"), (42,)]
        self.query.return_value.fetchall.return_value = [
            (7, "imported", 0, "bend", "A bend.", "", "memorized", "", [])
        ]
        response = self.client.get("/vocabulary/flashcards", params={**scope, "batch": 2})
        page = BeautifulSoup(response.text, "html.parser")
        self.assertEqual(page.select_one("#studyCounter").text, "Card 41 of 81")
        self.assertIn("Familiar", page.select_one('#shuffleForm [aria-current="true"]').text)
        self.assertEqual(page.select_one(".flashcard")["data-rating"], "memorized")
        self.assertEqual(page.select_one('#shuffleForm [name="book_id"]')["value"], "imported")
        self.assertEqual(page.select_one('#exitShuffle [name="reverse"]')["value"], "true")
        self.assertIsNone(page.select_one('#exitShuffle [name="shuffle"]'))
        for field in ("previous_batch_url", "next_batch_url"):
            params = parse_qs(urlsplit(response.context[field]).query)
            for key, value in scope.items():
                self.assertEqual(params[key], [value])
        result = self.client.get("/api/vocabulary/locate", params={**scope, "query": "bend"})
        self.assertEqual(result.json(), {"batch": 2, "index": 1})
        sql, args = self.query.call_args.args
        self.assertIn("ORDER BY shuffled.slot", sql)
        self.assertEqual(args, (UUID(token), "imported", "bend"))

    def test_imported_deck_uses_regular_cards_without_a_book_link(self):
        self.query.return_value.fetchone.return_value = (1, 0, 1, 0)
        self.query.return_value.fetchall.return_value = [
            (7, "imported", 0, "example", "An example.", DETAILED_EXPLANATION, "familiar", "a typical case", [])
        ]
        page = BeautifulSoup(self.client.get("/vocabulary/flashcards?book_id=imported").text, "html.parser")
        self.assertIn("Imported words", page.select_one(".card-meta").text)
        self.assertEqual(page.select_one(".flashcard")["data-rating"], "familiar")
        self.assertIsNone(page.select_one('a[href^="/read/"]'))
        self.assertEqual(page.select_one(".sentence mark").text, "example")
        self.assertEqual(len(page.select(".card-back-content li")), 3)
        self.assertIsNotNone(page.select_one(".visual-association"))
        self.assertIn("a typical case", str(page))

    def test_missing_key_leaves_book_decks_available(self):
        self.query.return_value.fetchall.return_value = [("test_data", 1)]
        with patch.object(server, "openai_client", None):
            page = self.client.get("/flashcards")
            self.assertIn("OPENAI_API_KEY", page.text)
            self.assertIn("Study book", page.text)
            result = self.client.post("/api/flashcards/analyze", json={"text": "example"})
            self.assertEqual(result.status_code, 503)
            result = self.client.post("/api/flashcards/import", json=self.entry)
            self.assertEqual(result.status_code, 503)

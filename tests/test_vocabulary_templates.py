import hashlib
import re
import unittest
from unittest.mock import MagicMock, patch
from pathlib import Path
from types import SimpleNamespace

from bs4 import BeautifulSoup

import server
from tests.test_vocabulary_explanations import DETAILED_EXPLANATION, LEGACY_EXPLANATION


class FlashcardTemplateTests(unittest.TestCase):
    def test_search_converts_one_based_numbers_to_batch_positions(self):
        db = MagicMock()
        db.return_value.__enter__.return_value.execute.return_value.fetchone.return_value = (81,)
        with patch.object(server, "ensure_new_words_table", return_value=True), patch.object(server, "get_db_connection", db):
            self.assertEqual(server.locate_flashcard("40"), {"batch": 1, "index": 39})
            self.assertEqual(server.locate_flashcard("41"), {"batch": 2, "index": 0})
            for number in ("0", "82"):
                with self.assertRaises(server.HTTPException) as error:
                    server.locate_flashcard(number)
                self.assertEqual(error.exception.status_code, 400)

    def test_word_search_normalizes_phrase_and_keeps_book_and_order(self):
        db = MagicMock()
        query = db.return_value.__enter__.return_value.execute
        query.return_value.fetchone.side_effect = [(43,), (None,)]
        with patch.object(server, "ensure_new_words_table", return_value=True), patch.object(server, "get_db_connection", db):
            match = server.locate_flashcard("  Wind   UP ", "sample_data", reverse=True)
            self.assertEqual(match, {"batch": 2, "index": 2})
            sql, params = query.call_args.args
            self.assertEqual(params, ("sample_data", "wind up"))
            self.assertIn(server.flashcard_order(True), sql)
            with self.assertRaises(server.HTTPException) as error:
                server.locate_flashcard("missing")
            self.assertEqual(error.exception.status_code, 404)

    EXAMPLES = [
        "This diagram is a clear example of symmetry.",
        "Her response provides an example of calm leadership.",
        "Use this calculation as an example when solving the next problem.",
    ]

    def render_flashcards(self, examples=None, dictionary_meaning="Noun. A typical case.",
                          visual_association="", association_why="", **overrides) -> BeautifulSoup:
        if examples is None:
            examples = self.EXAMPLES
        template = server.templates.env.get_template("flashcards.html")
        context = dict(
            request=SimpleNamespace(
                url=SimpleNamespace(path="/vocabulary/flashcards", query="")
            ),
            flashcards=[{
                "id": 7,
                "book_id": "sample_data",
                "book_title": "Sample Book",
                "chapter_index": 0,
                "chapter_number": 1,
                "location_label": "Chapter 1",
                "page_number": 1,
                "word": "example",
                "sentence": "This is an example sentence.",
                "highlighted_sentence": "This is an <mark>example</mark> sentence.",
                "ai_explanation": LEGACY_EXPLANATION,
                "pronunciation": "/ɪɡˈzæmpəl/",
                "context_meaning": "A representative case used to explain an idea.",
                "dictionary_meaning": dictionary_meaning,
                "examples": examples,
                "visual_association": visual_association,
                "association_why": association_why,
                "rating": None,
                "note": "",
                "created_at": None,
            }],
            book_id="sample_data",
            book_title="Sample Book",
            rating_counts={"unfamiliar": 0, "familiar": 0, "memorized": 0},
            total_count=1,
            notes_by_id={"7": ""},
            batch_offset=0,
            current_batch=1,
            active_index=0,
            previous_batch_url=None,
            next_batch_url=None,
        )
        html = template.render(**(context | overrides))
        return BeautifulSoup(html, "html.parser")

    def test_ai_panel_has_no_manual_or_automatic_note_save(self):
        page = self.render_flashcards()
        self.assertIsNotNone(page.select_one("#askNote"))
        self.assertIsNotNone(page.select_one("#previousNote"))
        self.assertIsNone(page.select_one("#saveNote"))
        self.assertNotIn("saveNote(", str(page))
        self.assertNotIn("/note`", str(page))

    def test_a_later_flashcard_batch_shows_its_position_in_the_full_deck(self):
        page = self.render_flashcards(batch_offset=40, total_count=99)
        self.assertEqual(page.select_one("#studyCounter").get_text(strip=True), "Card 41 of 99")

    def test_card_has_two_pronunciation_controls_without_rendering_general_meaning(self):
        page = self.render_flashcards()
        card = page.select_one(".flashcard")
        controls = page.select(".pronounce-button")

        self.assertIsNotNone(card)
        self.assertEqual(card.name, "div")
        self.assertIsNone(card.get("role"))
        self.assertIsNone(card.get("tabindex"))
        self.assertIsNone(card.get("aria-label"))
        self.assertIsNone(page.select_one(".card-front").get("inert"))
        card_back = page.select_one(".card-back")
        self.assertEqual(card_back.get("inert"), "")
        self.assertEqual(card_back.get("role"), "region")
        self.assertEqual(card_back.get("tabindex"), "0")
        self.assertEqual(card_back.get("aria-label"), "Definition and examples for example")
        self.assertIsNotNone(page.select_one("#flipCard"))
        self.assertIsNone(card.select_one("#flipCard"))
        self.assertIsNotNone(page.find("script", src="/static/flashcard_interactions.js"))
        self.assertEqual(len(controls), 2)
        self.assertEqual(
            [control.get("data-pronunciation") for control in controls],
            ["example", "example"],
        )
        self.assertTrue(all(control.get("aria-label") == "Pronounce example" for control in controls))
        self.assertIn("/ɪɡˈzæmpəl/", page.get_text(" ", strip=True))
        self.assertIn(
            "A representative case used to explain an idea.",
            page.get_text(" ", strip=True),
        )
        self.assertNotIn("General meaning", page.get_text(" ", strip=True))

    def test_dictionary_meaning_between_context_and_examples(self):
        page = self.render_flashcards()
        self.assertEqual([title.text for title in page.select(".card-back-content .meaning-title")],
                         ["Context meaning", "Dictionary meaning", "Examples", "🐙 Visual association"])
        self.assertEqual(page.select(".meaning-title + .meaning-text")[1].text, "Noun. A typical case.")
        self.assertIsNone(page.select_one(".add-definition"))
        old_card = self.render_flashcards(dictionary_meaning="")
        self.assertEqual(old_card.select_one(".add-definition")["data-id"], "7")
        self.assertEqual(old_card.select_one(".add-association")["data-id"], "7")

    def test_legacy_card_offers_dictionary_generation_alongside_general_meaning(self):
        template = server.templates.get_template("flashcard_back.html")
        entry = {"id": 7, **server.flashcard_back_fields(LEGACY_EXPLANATION)}
        page = BeautifulSoup(template.render(entry=entry), "html.parser")
        self.assertIn("A thing characteristic of its kind.", page.text)
        self.assertEqual(page.select_one(".add-definition").text, "Generate dictionary meaning")
        self.assertEqual(page.select_one(".add-definition")["data-id"], "7")

    def test_visual_association_follows_examples_and_is_plain_text(self):
        scene = "You shake someone’s hand. Their palm feels cold and sweaty."
        old = self.render_flashcards(visual_association=scene)
        self.assertEqual(old.select_one(".add-association").text, "Explain this association")
        self.assertTrue(old.select_one(".association-why").has_attr("hidden"))
        why = "The cold, damp palm is what feels clammy."
        page = self.render_flashcards(visual_association=scene, association_why=why)
        block = page.select_one(".card-back-content .meaning-block:last-child")
        self.assertEqual(block.select_one(".meaning-title").text, "🐙 Visual association")
        self.assertEqual(block.select_one(".meaning-text").text, scene)
        self.assertIn(why, block.select_one(".association-why").text)
        self.assertNotIn("hidden", block.select_one(".association-why").attrs)
        self.assertIsNone(page.select_one(".add-association"))

    def test_dictionary_lines_have_no_extra_blank_rows(self):
        page = self.render_flashcards(dictionary_meaning=" First sense.\n\nSecond sense. ")
        block = page.find(class_="meaning-title", string="Dictionary meaning").parent
        self.assertEqual([line.text for line in block.select(".meaning-text")], ["First sense.", "Second sense."])

    def test_card_back_renders_exactly_three_generated_examples(self):
        page = self.render_flashcards()
        back = page.select_one(".card-back-content")

        self.assertEqual(
            [title.get_text(" ", strip=True) for title in back.select(".meaning-title")].count("Examples"),
            1,
        )
        self.assertEqual(
            [item.get_text(" ", strip=True) for item in back.select(".meaning-list > li")],
            self.EXAMPLES,
        )

    def test_card_back_omits_examples_section_when_none_were_generated(self):
        page = self.render_flashcards(examples=[])
        back = page.select_one(".card-back-content")
        back_text = back.get_text(" ", strip=True)

        self.assertNotIn("Examples", back_text)
        self.assertEqual(back.select(".meaning-list > li"), [])
        self.assertIn("/ɪɡˈzæmpəl/", back_text)
        self.assertIn("A representative case used to explain an idea.", back_text)

    def test_card_back_grows_with_long_examples_and_keeps_controls_before_notes(self):
        page = self.render_flashcards(examples=["A long example sentence. " * 20] * 3)
        stylesheet = page.find("style").get_text(" ", strip=True)
        card_back_rule = re.search(r"\.card-back\s*\{([^}]*)\}", stylesheet)

        self.assertIsNotNone(card_back_rule)
        self.assertNotRegex(card_back_rule.group(1), r"overflow(-y)?\s*:|\b(max-)?height\s*:")
        self.assertRegex(stylesheet, r"\.card-face\s*\{[^}]*grid-area:\s*1 / 1")
        self.assertEqual([child["class"][0] for child in page.select(".study-panel > *")],
                         ["reviewer", "note-panel"])
        self.assertIsNotNone(page.select_one(".reviewer > #ratingForm + .review-controls + .study-copy"))
        self.assertNotRegex(stylesheet, r"\.reviewer\s*\{[^}]*min-height:")

    def test_flip_keeps_both_faces_in_layout_without_moving_the_page(self):
        page = self.render_flashcards()
        css = page.style.get_text()
        self.assertRegex(css, r"\.card-face\[inert\]\s*\{[^}]*visibility:\s*hidden")
        self.assertNotRegex(css, r"\.card-face\[inert\]\s*\{[^}]*(contain:\s*size|display:\s*none)")
        self.assertNotIn("rotateY(", css)
        script = page.find("script", src=False).get_text()
        flip = re.search(r"function flipCurrentCard\(\)\s*\{(.*?)\n\s*\}", script, re.S)
        self.assertIsNotNone(flip)
        self.assertIn("preventScroll: true", flip.group(1))
        self.assertNotRegex(flip.group(1), r"(revealCard|scrollIntoView|updateUi|syncNotePanel)\(")

    def test_three_ratings_are_directly_below_card_with_shortcuts(self):
        page = self.render_flashcards()
        form = page.select_one(".reviewer > .flashcard + #ratingForm")
        self.assertEqual(form["method"], "post")
        self.assertEqual(form["action"], "/vocabulary/toggle")
        self.assertEqual(form.select_one('[name="word_id"]')["value"], "7")
        self.assertEqual(
            [(button["value"], button.span.text, button.kbd.text, button["aria-keyshortcuts"])
             for button in form.select('button[type="submit"][name="rating"]')],
            [("unfamiliar", "Unfamiliar", "<", "<"), ("familiar", "Familiar", ">", ">"),
             ("memorized", "Memorized", "?", "?")],
        )
        self.assertIsNone(page.select_one("#againForm, #memorizedForm"))
        self.assertNotIn("Again", page.get_text())
        self.assertNotIn("Remembered", page.get_text())

    def test_shuffle_row_precedes_navigation_in_normal_and_shuffled_decks(self):
        for shuffle in (None, "session"):
            page = self.render_flashcards(shuffle=shuffle)
            controls = page.select_one(".reviewer > #ratingForm + .review-controls")
            self.assertIsNotNone(controls)
            form = controls.find(recursive=False)
            self.assertEqual(form["id"], "shuffleForm")
            self.assertEqual([button.span.text for button in form.select("button")],
                             ["Shuffle Unfamiliar", "Shuffle Familiar", "Shuffle Memorized"])
            self.assertIsNone(page.select_one("#shuffleDialog, #openShuffle"))
            navigation = controls.select_one(".card-navigation")
            self.assertIsNotNone(navigation)
            self.assertEqual([(button["id"], button["aria-keyshortcuts"]) for button in navigation.select("button")],
                             [("prevCard", "ArrowLeft"), ("flipCard", "Space Enter"), ("nextCard", "ArrowRight")])
            self.assertEqual(navigation.find_previous_sibling()["id"], "exitShuffle" if shuffle else "directionForm")
            self.assertEqual(navigation.find_next_sibling()["id"], "deleteForm")

    def test_direction_button_preserves_book_and_restarts_deck(self):
        for reverse in (False, True):
            page = self.render_flashcards(reverse=reverse)
            form = page.select_one("#directionForm")
            shuffle = page.select_one(".review-controls > #shuffleForm")
            self.assertEqual(shuffle.select_one('[name="book_id"]')["value"], "sample_data")
            self.assertEqual(bool(shuffle.select_one('[name="reverse"]')), reverse)
            fields = {field["name"]: field["value"] for field in form.select("input")}
            expected = {"book_id": "sample_data"}
            if not reverse:
                expected["reverse"] = "true"
            self.assertEqual(form.button.get_text(strip=True), "Start at first card" if reverse else "Start at last card")
            self.assertEqual(fields, expected)

    def test_delete_submits_immediately_without_confirmation(self):
        page = self.render_flashcards()
        delete_form = page.select_one("#deleteForm")
        rendered_scripts = "\n".join(
            script.get_text("\n", strip=False)
            for script in page.find_all("script")
            if not script.get("src")
        )

        self.assertEqual(delete_form.get("method"), "post")
        self.assertEqual(delete_form.get("action"), "/vocabulary/delete")
        self.assertEqual(delete_form.select_one("#deleteWordId").get("value"), "7")
        self.assertEqual(
            delete_form.select_one('input[name="return_to"]').get("value"),
            "/vocabulary/flashcards",
        )
        self.assertNotIn("window.confirm", rendered_scripts)
        self.assertNotIn('deleteForm.addEventListener("submit"', rendered_scripts)


class ReaderTemplateTests(unittest.TestCase):
    def test_tooltip_opens_the_saved_card_by_id(self):
        page = self.render_reader()
        self.assertEqual(page.select_one("#meaning-tooltip .open-card-back")["aria-controls"], "word-card")
        self.assertIsNotNone(page.select_one("dialog#word-card"))
        db = MagicMock()
        conn = db.return_value.__enter__.return_value
        conn.execute.return_value.fetchone.return_value = (DETAILED_EXPLANATION,)
        with patch.object(server, "get_db_connection", db), patch.object(server, "ensure_new_words_table", return_value=True):
            response = server.vocabulary_card_back(SimpleNamespace(), 42)
        self.assertEqual(conn.execute.call_args.args[1], (42,))
        back = BeautifulSoup(response.body, "html.parser")
        self.assertEqual([t.text for t in back.select(".meaning-title")],
                         ["Context meaning", "Dictionary meaning", "Examples", "🐙 Visual association"])
        self.assertIn(server.extract_visual_association(DETAILED_EXPLANATION), back.text)
        self.assertEqual(back.select_one(".association-why span").text, server.extract_association_why(DETAILED_EXPLANATION))
        self.assertEqual(len(back.select("li")), 3)
        self.assertIn("/ɪɡˈzæmpəl/", back.text)

    def test_reader_script_url_changes_with_its_contents(self):
        script_path = Path(server.__file__).parent / "static" / "reader_interactions.js"
        version = hashlib.sha256(script_path.read_bytes()).hexdigest()
        scripts = [script.get("src") for script in self.render_reader().select("script[src]")]
        self.assertIn(f"/static/reader_interactions.js?v={version}", scripts)

    def test_both_card_views_request_the_current_generation_script(self):
        script_path = Path(server.__file__).parent / "static" / "flashcard_back.js"
        version = hashlib.sha256(script_path.read_bytes()).hexdigest()
        for page in (self.render_reader(), FlashcardTemplateTests().render_flashcards()):
            scripts = [script["src"] for script in page.select('script[src^="/static/flashcard_back.js"]')]
            self.assertEqual(scripts, [f"/static/flashcard_back.js?v={version}"])

    def render_reader(self) -> BeautifulSoup:
        template = server.templates.env.get_template("reader.html")
        html = template.render(
            book=SimpleNamespace(
                metadata=SimpleNamespace(title="Sample Book", authors=["Reader3 Tests"]),
                toc=[],
            ),
            book_id="sample_data",
            book_format="epub",
            current_chapter_index=0,
            current_page=1,
            current_page_html="<p>An example sentence.</p>",
            next_page=None,
            prev_page=None,
            toc_page_map={},
            total_pages=1,
        )
        return BeautifulSoup(html, "html.parser")

    def test_reader_tooltip_has_standalone_pronunciation_control(self):
        page = self.render_reader()
        speech_script = page.find("script", src="/static/speech.js")
        interaction_script = page.select_one('script[src^="/static/reader_interactions.js?"]')
        tooltip = page.select_one("#meaning-tooltip")
        word = page.select_one("#meaning-tooltip-word")
        control = page.select_one("#meaning-tooltip-pronounce")

        self.assertIsNotNone(speech_script)
        self.assertIsNotNone(interaction_script)
        self.assertIsNotNone(tooltip)
        self.assertIsNotNone(word)
        self.assertIsNotNone(control)
        self.assertEqual(control.name, "button")
        self.assertEqual(control.get("aria-label"), "Pronounce saved word")
        self.assertEqual(tooltip.get("inert"), "")
        self.assertIsNone(control.find_parent(class_="saved-word"))


if __name__ == "__main__":
    unittest.main()

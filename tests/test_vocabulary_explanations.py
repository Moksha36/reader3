import csv
import io
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch, MagicMock

import server


LEGACY_EXPLANATION = """
<div class="meaning-block">
  <div class="meaning-text">/ɪɡˈzæmpəl/</div>
</div>
<div class="meaning-block">
  <div class="meaning-title">Context meaning</div>
  <div class="meaning-text">A representative case used to explain an idea.</div>
</div>
<div class="meaning-block">
  <div class="meaning-title">General meaning</div>
  <ol class="meaning-list"><li>A thing characteristic of its kind.</li></ol>
</div>
"""

PREVIOUS_EXPLANATION = """
<div class="meaning-block">
  <div class="meaning-text">/ɪɡˈzæmpəl/</div>
</div>
<div class="meaning-block">
  <div class="meaning-title">Context meaning</div>
  <div class="meaning-text">Here it means a representative case. The writer uses it to make an abstract point concrete.</div>
</div>
<div class="meaning-block">
  <div class="meaning-title">Examples</div>
  This text is not an example sentence.
  <ol class="meaning-list">
    <li>This diagram is a clear <strong>example</strong> of symmetry.</li>
    <li>Her response provides an example of calm leadership.</li>
    <li>Use this calculation as an example when solving the next problem.</li>
  </ol>
</div>
"""


DICTIONARY_BLOCK = """
<div class="meaning-block">
  <div class="meaning-title">Dictionary meaning</div>
  <div class="meaning-text">Noun. A thing typical of its kind.</div>
</div>
"""
WITHOUT_SCENE = PREVIOUS_EXPLANATION.replace(
    '<div class="meaning-block">\n  <div class="meaning-title">Examples',
    DICTIONARY_BLOCK + '<div class="meaning-block">\n  <div class="meaning-title">Examples',
)
SCENE = "You pick one tile from the box and hold it up to show everyone the pattern."
WHY = "That single tile is an example because it shows the pattern shared by the whole box."
DETAILED_EXPLANATION = WITHOUT_SCENE + f"""
<div class="meaning-block">
  <div class="meaning-title">Visual association</div>
  <div class="meaning-text">{SCENE}</div>
  <div class="association-why">{WHY}</div>
</div>
"""


class FakeResponses:
    def __init__(self, output_text):
        self.request = None
        self.output_text = output_text

    def create(self, **kwargs):
        self.request = kwargs
        return SimpleNamespace(output_text=self.output_text)


class FakeOpenAIClient:
    def __init__(self, output_text=DETAILED_EXPLANATION):
        self.responses = FakeResponses(output_text)


class VocabularyExplanationTests(unittest.TestCase):
    def test_translation_requests_detailed_context_and_three_same_sense_examples(self):
        fake_client = FakeOpenAIClient()
        previous_client = server.openai_client
        server.openai_client = fake_client
        try:
            result = server.translate_word_with_openai(
                "example",
                "This is an example sentence.",
            )
        finally:
            server.openai_client = previous_client

        system_prompt = fake_client.responses.request["input"][0]["content"]
        self.assertEqual(result, DETAILED_EXPLANATION.strip())
        self.assertEqual(system_prompt.count('<div class="meaning-block">'), 5)
        self.assertIn(server.VISUAL_ASSOCIATION_INSTRUCTION, system_prompt)
        self.assertIn(server.ASSOCIATION_WHY_INSTRUCTION, system_prompt)
        self.assertIn('<div class="meaning-title">Visual association</div>', system_prompt)
        self.assertIn("Dictionary meaning", system_prompt)
        self.assertIn(server.DICTIONARY_INSTRUCTION, system_prompt)
        self.assertIn("exactly one sense", system_prompt)
        self.assertIn("matches the Context meaning", system_prompt)
        self.assertIn("Context meaning", system_prompt)
        self.assertIn("Use 2 to 4 concise sentences", system_prompt)
        self.assertIn('<div class="meaning-title">Examples</div>', system_prompt)
        self.assertEqual(system_prompt.count("<li>...</li>"), 3)
        self.assertIn("same contextual sense", system_prompt)
        self.assertNotIn("General meaning", system_prompt)

    def test_new_cards_require_a_scene_after_examples(self):
        self.assertEqual(server.flashcard_back_fields(DETAILED_EXPLANATION)["visual_association"], SCENE)
        self.assertEqual(server.flashcard_back_fields(WITHOUT_SCENE)["visual_association"], "")
        self.assertFalse(server.is_valid_vocabulary_explanation(WITHOUT_SCENE))
        self.assertFalse(server.is_valid_vocabulary_explanation(DETAILED_EXPLANATION.replace(SCENE, " ")))
        self.assertFalse(server.is_valid_vocabulary_explanation(DETAILED_EXPLANATION.replace(WHY, " ")))
        self.assertEqual(server.flashcard_back_fields(DETAILED_EXPLANATION)["association_why"], WHY)

    def test_add_visual_association_preserves_saved_card_and_reuses_scene(self):
        db = MagicMock()
        conn = db.return_value.__enter__.return_value
        conn.execute.return_value.fetchone.return_value = ("example", "An example.", WITHOUT_SCENE)
        expected = {"visual_association": SCENE, "association_why": WHY}
        client = FakeOpenAIClient(json.dumps(expected))
        with patch.object(server, "get_db_connection", db), patch.object(server, "ensure_new_words_table", return_value=True):
            with patch.object(server, "openai_client", client):
                result = server.add_visual_association(17)
            request = client.responses.request
            self.assertIn(server.VISUAL_ASSOCIATION_INSTRUCTION, request["instructions"])
            self.assertIn(server.ASSOCIATION_WHY_INSTRUCTION, request["instructions"])
            self.assertEqual(request["text"]["format"]["schema"]["required"], list(expected))
            self.assertIn("Sentence: An example.", request["input"])
            self.assertIn(server.extract_context_meaning(WITHOUT_SCENE), request["input"])
            saved, word_id, original = conn.execute.call_args.args[1]
            self.assertEqual((word_id, original), (17, WITHOUT_SCENE))
            self.assertTrue(server.is_valid_vocabulary_explanation(saved))
            self.assertEqual(result, expected)
            self.assertEqual(server.flashcard_back_fields(saved), server.flashcard_back_fields(original) | result)
            conn.execute.return_value.fetchone.return_value = ("example", "An example.", saved)
            with patch.object(server, "openai_client", None):
                self.assertEqual(server.add_visual_association(17), result)

    def test_saved_scene_gets_an_explanation_without_changing_the_scene(self):
        old = DETAILED_EXPLANATION.replace(f'<div class="association-why">{WHY}</div>', "")
        client = FakeOpenAIClient(json.dumps({"association_why": WHY}))
        with patch.object(server, "load_flashcard_section_source", return_value=("example", "An example.", old)), \
                patch.object(server, "openai_client", client), patch.object(server, "save_flashcard_section") as save:
            result = server.add_visual_association(17)
        self.assertIn(SCENE, client.responses.request["input"])
        self.assertEqual(client.responses.request["text"]["format"]["schema"]["required"], ["association_why"])
        self.assertEqual(result, {"visual_association": SCENE, "association_why": WHY})
        save.assert_called_once_with(17, old, "Visual association", SCENE, WHY)

    def test_bad_association_response_does_not_write_a_partial_result(self):
        with patch.object(server, "load_flashcard_section_source", return_value=("example", "An example.", WITHOUT_SCENE)), \
                patch.object(server, "save_flashcard_section") as save:
            for raw in ("oops", '{"visual_association":"a scene","association_why":"  "}'):
                with patch.object(server, "openai_client", FakeOpenAIClient(raw)), self.assertRaises(server.HTTPException):
                    server.add_visual_association(17)
            save.assert_not_called()

    def test_legacy_explanation_keeps_pronunciation_and_context_available(self):
        self.assertEqual(server.extract_pronunciation(LEGACY_EXPLANATION), "/ɪɡˈzæmpəl/")
        self.assertEqual(
            server.extract_context_meaning(LEGACY_EXPLANATION),
            "A representative case used to explain an idea.",
        )

    def test_definition_required_for_new_explanations_and_legacy_definitions_readable(self):
        self.assertFalse(server.is_valid_vocabulary_explanation(PREVIOUS_EXPLANATION))
        self.assertEqual(len(server.extract_examples(PREVIOUS_EXPLANATION)), 3)
        empty = DETAILED_EXPLANATION.replace("Noun. A thing typical of its kind.", "")
        self.assertFalse(server.is_valid_vocabulary_explanation(empty))
        fields = server.flashcard_back_fields(LEGACY_EXPLANATION)
        self.assertEqual(fields["dictionary_meaning"], "")
        self.assertEqual(fields["general_meaning"], "A thing characteristic of its kind.")

    def test_legacy_senses_survive_dictionary_generation(self):
        client = FakeOpenAIClient("Noun. A typical instance.")
        with patch.object(server, "get_db_connection") as db, patch.object(
            server, "ensure_new_words_table", return_value=True
        ), patch.object(server, "openai_client", client):
            conn = db.return_value.__enter__.return_value
            row = conn.execute.return_value.fetchone
            row.return_value = ("example", "An example.", LEGACY_EXPLANATION)
            result = server.add_dictionary_meaning(17)
            saved = conn.execute.call_args.args[1][0]
            fields = server.flashcard_back_fields(saved)
            self.assertEqual(fields["general_meaning"], "A thing characteristic of its kind.")
            self.assertEqual(fields["dictionary_meaning"], "Noun. A typical instance.")
            row.return_value = ("example", "An example.", saved)
            with patch.object(server, "openai_client", None):
                self.assertEqual(server.add_dictionary_meaning(17), result)

    def test_missing_definition_uses_saved_sense_for_ambiguous_word(self):
        sentence = "She pulled the canoe onto the bank."
        context = "Here bank refers to the land along the river."
        explanation = f'<div class="meaning-block"><div class="meaning-title">Context meaning</div><div class="meaning-text">{context}</div></div>'
        db = MagicMock()
        db.return_value.__enter__.return_value.execute.return_value.fetchone.return_value = (
            "bank", sentence, explanation
        )
        client = FakeOpenAIClient("Noun. Land bordering a river.")
        with patch.object(server, "get_db_connection", db), patch.object(server, "ensure_new_words_table", return_value=True), \
                patch.object(server, "openai_client", client):
            server.add_dictionary_meaning(18)
        request = client.responses.request
        self.assertIn(server.DICTIONARY_INSTRUCTION, request["instructions"])
        self.assertIn(sentence, request["input"])
        self.assertIn(f"Context meaning: {context}", request["input"])

    def test_add_definition_preserves_examples_and_reuses_saved_result(self):
        db = MagicMock()
        conn = db.return_value.__enter__.return_value
        conn.execute.return_value.fetchone.return_value = ("example", "An example.", PREVIOUS_EXPLANATION)
        client = FakeOpenAIClient("Noun. A typical instance.")
        with patch.object(server, "get_db_connection", db), patch.object(server, "ensure_new_words_table", return_value=True):
            with patch.object(server, "openai_client", client):
                result = server.add_dictionary_meaning(17)
            saved, word_id, original = conn.execute.call_args.args[1]
            self.assertEqual((word_id, original), (17, PREVIOUS_EXPLANATION))
            self.assertEqual(server.extract_dictionary_meaning(saved), "Noun. A typical instance.")
            self.assertEqual(server.extract_examples(saved), server.extract_examples(original))
            self.assertEqual(server.extract_context_meaning(saved), server.extract_context_meaning(original))
            conn.execute.return_value.fetchone.return_value = ("example", "An example.", saved)
            with patch.object(server, "openai_client", None):
                self.assertEqual(server.add_dictionary_meaning(17), result)

    def test_examples_are_normalized_from_direct_list_items(self):
        self.assertEqual(
            server.extract_examples(DETAILED_EXPLANATION),
            [
                "This diagram is a clear example of symmetry.",
                "Her response provides an example of calm leadership.",
                "Use this calculation as an example when solving the next problem.",
            ],
        )

    def test_legacy_explanation_without_examples_returns_empty_list(self):
        self.assertEqual(server.extract_examples(LEGACY_EXPLANATION), [])

    def test_examples_require_exactly_three_flat_list_items(self):
        malformed_explanations = {
            "two items": DETAILED_EXPLANATION.replace(
                "    <li>Use this calculation as an example when solving the next problem.</li>\n",
                "",
            ),
            "four items": DETAILED_EXPLANATION.replace(
                "  </ol>",
                "    <li>A fourth example must be rejected.</li>\n  </ol>",
            ),
            "nested list": DETAILED_EXPLANATION.replace(
                "<li>This diagram is a clear <strong>example</strong> of symmetry.</li>",
                "<li>This diagram is an example.<ul><li>Nested text</li></ul></li>",
            ),
        }

        for label, explanation in malformed_explanations.items():
            with self.subTest(label=label):
                self.assertEqual(server.extract_examples(explanation), [])

    def test_translation_rejects_malformed_model_response(self):
        fake_client = FakeOpenAIClient("<div class=\"meaning-block\">incomplete</div>")
        previous_client = server.openai_client
        server.openai_client = fake_client
        try:
            result = server.translate_word_with_openai(
                "example",
                "This is an example sentence.",
            )
        finally:
            server.openai_client = previous_client

        self.assertEqual(result, "")


class VocabularyExportTests(unittest.TestCase):
    def test_export_header_and_row_use_context_column_four_and_sentence_column_eight(self):
        expected_header = ["word", "", "", "context meaning", "", "", "", "sentence"]
        sentence = 'The author said, "This is an example."\nThen continued.'

        self.assertEqual(
            getattr(server, "VOCABULARY_EXPORT_HEADER", None),
            expected_header,
        )
        try:
            row = server.vocabulary_export_row(
                word="example",
                sentence=sentence,
                ai_explanation=LEGACY_EXPLANATION,
            )
        except TypeError as exc:
            self.fail(f"vocabulary_export_row must accept the source sentence: {exc}")

        self.assertEqual(len(row), 8)
        self.assertEqual(row[0], "example")
        self.assertEqual(row[3], "A representative case used to explain an idea.")
        self.assertEqual(row[7], sentence)
        self.assertNotIn("/ɪɡˈzæmpəl/", row)

        response = server.csv_response([expected_header, row], "vocabulary.csv")
        decoded_rows = list(csv.reader(io.StringIO(response.body.decode("utf-8-sig"))))
        self.assertEqual(decoded_rows[1][7], sentence)
        self.assertEqual(len(decoded_rows[1]), 8)


if __name__ == "__main__":
    unittest.main()

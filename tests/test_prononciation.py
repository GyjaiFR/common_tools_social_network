"""Tests du mécanisme transverse de prononciation des mots étrangers.

Phonémiseur factice injecté : aucun espeak ni modèle requis.
"""

import unittest

from atelier_commun.prononciation import (
    PronunciationError,
    merge_lexicons,
    phonemize_mixed,
    validate_lexicon,
)

LEXIQUE = {"calle": "es", "salida": "es", "rua": "pt", "saída": "pt",
           "saida": "pt"}


class FakePhonemizer:
    def __init__(self):
        self.calls = []

    def __call__(self, text, voice):
        self.calls.append((text, voice))
        return [[voice, ":", text]]


class TestPhonemizeMixed(unittest.TestCase):
    def test_foreign_words_in_their_language(self):
        fake = FakePhonemizer()
        phonemize_mixed("Calle and salida, rua and saída.", "en-us",
                        LEXIQUE, phonemizer=fake)
        voices = [voice for _text, voice in fake.calls]
        self.assertEqual(voices.count("es"), 2)   # calle, salida
        self.assertEqual(voices.count("pt"), 2)   # rua, saída
        self.assertIn("en-us", voices)

    def test_no_foreign_word_is_plain_phonemization(self):
        fake = FakePhonemizer()
        result = phonemize_mixed("Spain or Portugal?", "en-us",
                                 LEXIQUE, phonemizer=fake)
        self.assertEqual(fake.calls, [("Spain or Portugal?", "en-us")])
        self.assertEqual(result, [["en-us", ":", "Spain or Portugal?"]])

    def test_empty_or_missing_lexicon_is_plain_phonemization(self):
        for lexicon in (None, {}):
            fake = FakePhonemizer()
            phonemize_mixed("Calle.", "en-us", lexicon, phonemizer=fake)
            self.assertEqual(fake.calls, [("Calle.", "en-us")])

    def test_case_insensitive_and_whole_word_only(self):
        fake = FakePhonemizer()
        phonemize_mixed("CALLE, calles and callero.", "en-us",
                        LEXIQUE, phonemizer=fake)
        voices = [voice for _text, voice in fake.calls]
        self.assertEqual(voices.count("es"), 1)  # CALLE seulement

    def test_longest_word_wins(self):
        fake = FakePhonemizer()
        phonemize_mixed("saída", "en-us",
                        {"sai": "fr", "saída": "pt"}, phonemizer=fake)
        self.assertEqual(fake.calls, [("saída", "pt")])

    def test_phonemes_injected_in_clause_order(self):
        def fake(text, voice):
            return [[f"<{voice}:{text.strip()}>"]]

        result = phonemize_mixed("the calle sign", "en-us",
                                 LEXIQUE, phonemizer=fake)
        self.assertEqual(
            result,
            [["<en-us:the>", "<es:calle>", " ", "<en-us:sign>"]])


class TestLexicon(unittest.TestCase):
    def test_validate_normalizes(self):
        self.assertEqual(validate_lexicon({" Calle ": " es "}),
                         {"calle": "es"})

    def test_validate_rejects_invalid_entries(self):
        for bad in ({"": "es"}, {"calle": ""}, {1: "es"}, {"calle": 2}):
            with self.assertRaises(PronunciationError):
                validate_lexicon(bad)

    def test_merge_lexicons_later_wins(self):
        merged = merge_lexicons({"calle": "es", "rua": "pt"},
                                {"rua": "pt-br", "saída": "pt"})
        self.assertEqual(merged, {"calle": "es", "rua": "pt-br",
                                  "saída": "pt"})


if __name__ == "__main__":
    unittest.main()

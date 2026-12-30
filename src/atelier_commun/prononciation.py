"""Prononciation des mots étrangers dans leur langue (outil transverse).

Règle validée à l'écoute par Jean-Guy le 2026-12-30 sur le pilote
GeoGuessr Espagne/Portugal : un mot étranger prononcé par la voix
principale doit l'être **dans sa langue**, pas à la manière de la
langue principale (calle/rua/salida/saída dits « à l'anglaise »
sonnaient bizarrement ; basculés en es/pt, c'est validé). À appliquer
à **chaque projet de contenu**, dès qu'un mot étranger est prononcé :
le mécanisme et le format de lexique vivent ici, dans le projet
commun ; chaque projet fournit son lexique (mot -> voix espeak) et
l'étend au fil de ses contenus.

Mécanisme : phonémisation espeak basculée dans la langue du mot pour
les mots du lexique, phonèmes injectés dans la clause de la langue
principale, même voix TTS. Prérequis côté modèle : ses tokens doivent
couvrir les phonèmes produits (vérifié pour le modèle Kokoro
multi-langue : ʎ, ð, ʁ, ɐ… y existent). Limite assumée : le timbre et
l'intonation de la voix principale sont conservés, seule la
prononciation des mots bascule.

Usage, depuis chaque repo de projet :

    from atelier_commun.prononciation import phonemize_mixed

    LEXIQUE = {"calle": "es", "salida": "es", "rua": "pt", "saída": "pt"}
    phonemes = phonemize_mixed("Calle and salida.", "en-us", LEXIQUE)

Sans mot étranger connu, le résultat est identique à une
phonémisation espeak simple de la clause dans la langue principale.
"""

from __future__ import annotations

import re
from typing import Callable, Mapping, Optional

# Phonémiseur : (texte, voix espeak) -> phonèmes par phrase.
Phonemizer = Callable[[str, str], list[list[str]]]

# Lexique mot -> voix espeak. Clés en minuscules (comparaison
# insensible à la casse), valeurs = codes de voix espeak-ng
# (« es », « pt », « fr », « nl »…).
Lexicon = Mapping[str, str]


class PronunciationError(RuntimeError):
    """Phonémisation impossible (espeak absent, lexique invalide…)."""


def phonemize_espeak(text: str, espeak_voice: str) -> list[list[str]]:
    """Phonèmes espeak par phrase. ``piper_phonemize`` si installé ;
    repli sur le phonémiseur espeak-ng de piper-tts (même
    bibliothèque), car piper_phonemize n'est pas publié sur PyPI."""
    try:
        from piper_phonemize import phonemize_espeak as _phonemize
        return _phonemize(text, espeak_voice)
    except ImportError:
        pass
    try:
        from piper_tts.phonemize_espeak import EspeakPhonemizer
    except ImportError as exc:
        raise PronunciationError(
            "phonémisation espeak absente : pip install "
            "'atelier-commun[prononciation]' (piper-tts fournit le "
            "phonémiseur espeak-ng)") from exc
    return EspeakPhonemizer().phonemize(espeak_voice, text)


def validate_lexicon(lexicon: Lexicon) -> dict[str, str]:
    """Normalise et valide un lexique mot -> voix espeak.

    Clés passées en minuscules et dénudées ; toute entrée vide ou non
    textuelle est une erreur explicite plutôt qu'un silence.
    """
    normalized: dict[str, str] = {}
    for word, voice in lexicon.items():
        if not isinstance(word, str) or not isinstance(voice, str):
            raise PronunciationError(
                f"lexique de prononciation invalide : {word!r} -> "
                f"{voice!r} (mot et voix espeak textuels attendus)")
        key, value = word.strip().lower(), voice.strip()
        if not key or not value:
            raise PronunciationError(
                f"lexique de prononciation invalide : {word!r} -> "
                f"{voice!r} (mot et voix espeak non vides attendus)")
        normalized[key] = value
    return normalized


def merge_lexicons(*lexicons: Lexicon) -> dict[str, str]:
    """Fusionne des lexiques (les derniers écrasent les premiers).

    Permet à un projet de partir d'une base partagée puis d'ajouter
    ou corriger ses mots au fil des contenus.
    """
    merged: dict[str, str] = {}
    for lexicon in lexicons:
        merged.update(validate_lexicon(lexicon))
    return merged


def _lexicon_pattern(lexicon: Mapping[str, str]) -> re.Pattern[str]:
    # Plus longs d'abord : « saída » avant « saida »/« sai » éventuels.
    words = sorted(lexicon, key=len, reverse=True)
    return re.compile(
        r"\b(" + "|".join(re.escape(word) for word in words) + r")\b",
        re.IGNORECASE,
    )


def phonemize_mixed(text: str, base_voice: str,
                    lexicon: Optional[Lexicon] = None,
                    phonemizer: Optional[Phonemizer] = None,
                    ) -> list[list[str]]:
    """Phonèmes d'une clause, mots étrangers phonémisés dans leur langue.

    ``base_voice`` : voix espeak de la langue principale (ex.
    « en-us »). ``lexicon`` : mot -> voix espeak des mots étrangers
    connus du projet. ``phonemizer`` : phonémiseur injectable (tests,
    ou phonémiseur déjà configuré du projet) ; par défaut
    :func:`phonemize_espeak`.

    Sans mot étranger connu, identique à ``phonemizer(text,
    base_voice)``.
    """
    phonemize = phonemizer if phonemizer is not None else phonemize_espeak
    words = validate_lexicon(lexicon) if lexicon else {}
    if not words:
        return phonemize(text, base_voice)
    pattern = _lexicon_pattern(words)
    if not pattern.search(text):
        return phonemize(text, base_voice)
    phonemes: list[str] = []
    pos = 0
    for match in pattern.finditer(text):
        if match.start() > pos:
            for sentence in phonemize(text[pos:match.start()], base_voice):
                phonemes.extend(sentence)
        voice = words[match.group(1).lower()]
        for sentence in phonemize(match.group(1), voice):
            phonemes.extend(sentence)
        phonemes.append(" ")
        pos = match.end()
    if pos < len(text):
        for sentence in phonemize(text[pos:], base_voice):
            phonemes.extend(sentence)
    # Espaces doublés ou en bord : nettoyés, ponctuation conservée.
    cleaned: list[str] = []
    for phoneme in phonemes:
        if phoneme == " " and (not cleaned or cleaned[-1] in (" ", ",")):
            continue
        cleaned.append(phoneme)
    while cleaned and cleaned[-1] == " ":
        cleaned.pop()
    return [cleaned]

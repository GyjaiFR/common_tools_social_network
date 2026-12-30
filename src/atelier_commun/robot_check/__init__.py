"""Vérificateur « robot » : score 0–100 d'une génération TTS.

Usage librairie :
    from atelier_commun.robot_check import scorer
    resultat = scorer("audio.wav", texte="...", langue="en", asr=True)
    # {"score": ..., "verdict": "accepte"|"ecoute_humaine"|"rejete",
    #  "composantes": {...}, "metriques": {...}, ...}
"""
from __future__ import annotations

from pathlib import Path

from . import asr as _asr
from .metrics import analyze, load_audio, word_error_rate
from .scoring import POIDS, composantes, score_total, verdict

__all__ = ["scorer", "score_audio", "analyze", "load_audio", "word_error_rate", "POIDS"]


def scorer(audio: str | Path, texte: str, langue: str = "en",
           seuil: float = 75.0, asr: bool = False,
           modele_whisper: str = "base", whisper_local_only: bool = False,
           whisper_download_root: str | None = None,
           transcription: str | None = None) -> dict:
    """Score un fichier audio contre le texte attendu.

    - `asr=True` : transcription faster-whisper si disponible, sinon
      dégradation documentée (score sans intelligibilité, provisoire).
    - `transcription` : transcription fournie par l'appelant (tests,
      ASR externe) — prioritaire sur `asr`, aucun modèle chargé.
    """
    x, sr = load_audio(audio)
    metriques = analyze(x, sr, texte)
    avertissements: list[str] = []
    wer = None
    transcript = None
    if transcription is not None:
        transcript = transcription
    elif asr:
        transcript, raison = _asr.transcrire(
            x, sr, langue, modele=modele_whisper,
            local_only=whisper_local_only,
            download_root=whisper_download_root)
        if transcript is None:
            avertissements.append(
                f"ASR demandée mais indisponible ({raison}) : score calculé "
                "sans intelligibilité, verdict provisoire.")
    if transcript is not None:
        wer = round(word_error_rate(texte, transcript), 3)
    else:
        avertissements.append(
            "Intelligibilité non mesurée (pas d'ASR) : poids renormalisés "
            "sur débit/pauses/contour/voix, verdict provisoire.")
    comp = composantes(metriques, langue, wer)
    score = score_total(comp)
    verd, rejets = verdict(score, metriques, wer, seuil)
    return {
        "fichier": str(audio),
        "langue": langue,
        "score": score,
        "seuil": seuil,
        "verdict": verd,
        "rejets_durs": rejets,
        "composantes": comp,
        "poids": {k: POIDS[k] for k in comp},
        "wer": wer,
        "transcription": transcript,
        "metriques": metriques,
        "avertissements": avertissements,
    }


score_audio = scorer

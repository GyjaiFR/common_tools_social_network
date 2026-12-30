"""CLI atelier-commun.

    atelier robot-check audio.wav --texte "..." --langue en [--asr]
    atelier robot-check audio.wav --texte "..." --profil geoguessr

Sortie : JSON sur stdout. Code de sortie 0 = accepté, 1 = écoute humaine
ou rejeté (sous le seuil), 2 = erreur d'usage/lecture.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .robot_check import scorer


def charger_profil(nom: str, chemin: str | Path) -> dict:
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("PyYAML requis pour --profil (pip install pyyaml)") from exc
    data = yaml.safe_load(Path(chemin).read_text(encoding="utf-8")) or {}
    profils = data.get("profils", {})
    if nom not in profils:
        raise RuntimeError(
            f"profil « {nom} » absent de {chemin} "
            f"(disponibles : {', '.join(sorted(profils)) or 'aucun'})")
    return profils[nom]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="atelier", description=__doc__)
    sub = parser.add_subparsers(dest="commande", required=True)
    rc = sub.add_parser("robot-check", help="score robot d'une génération TTS")
    rc.add_argument("audio", help="fichier audio (wav, mp3, flac…)")
    rc.add_argument("--texte", required=True, help="texte attendu, ponctué")
    rc.add_argument("--langue", default=None, help="code langue (en, fr…)")
    rc.add_argument("--seuil", type=float, default=None,
                    help="seuil d'acceptation (défaut 75, ou celui du profil)")
    rc.add_argument("--profil", default=None, help="nom du profil dans profils.yaml")
    rc.add_argument("--profils", default="profils.yaml", help="chemin de profils.yaml")
    rc.add_argument("--asr", action="store_true",
                    help="mesurer l'intelligibilité via faster-whisper si dispo")
    rc.add_argument("--modele-whisper", default="base")
    rc.add_argument("--whisper-cache", default=None,
                    help="dossier de cache des modèles Whisper")
    rc.add_argument("--whisper-local-only", action="store_true",
                    help="ne jamais télécharger le modèle Whisper")
    rc.add_argument("--transcription", default=None,
                    help="transcription fournie (évite l'ASR)")
    args = parser.parse_args(argv)

    langue, seuil = args.langue, args.seuil
    try:
        if args.profil:
            profil = charger_profil(args.profil, args.profils)
            langue = langue or profil.get("langue", "en")
            if seuil is None:
                seuil = profil.get("seuil_robot")
        resultat = scorer(
            args.audio, texte=args.texte, langue=langue or "en",
            seuil=75.0 if seuil is None else float(seuil), asr=args.asr,
            modele_whisper=args.modele_whisper,
            whisper_local_only=args.whisper_local_only,
            whisper_download_root=args.whisper_cache,
            transcription=args.transcription)
    except (FileNotFoundError, RuntimeError, OSError) as exc:
        print(json.dumps({"erreur": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2
    if args.profil:
        resultat["profil"] = args.profil
    print(json.dumps(resultat, ensure_ascii=False, indent=2))
    return 0 if resultat["verdict"] == "accepte" else 1


if __name__ == "__main__":
    raise SystemExit(main())

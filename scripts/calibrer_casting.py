#!/usr/bin/env python3
"""Recalcule les scores du casting voix et imprime le classement.

    python scripts/calibrer_casting.py \
        --dossier ../geoguessr_tips/output/voice-casting \
        --whisper-cache ../geoguessr_tips/cache/casting/whisper

L'ASR (faster-whisper base, local uniquement) fournit le WER. Les scores
« avant » sont ceux du prototype, lus dans robot-scores.json du dossier.
Aucun audio n'est copié dans ce repo : le script lit le dossier du casting.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from atelier_commun.robot_check import scorer  # noqa: E402

TEXTES = {
    "en": ("Spain or Portugal? You have three seconds per street. "
           "Calle on the sign that's Spanish. Spain. Rua Portuguese. "
           "Portugal. The street sign gives it away."),
    "fr": ("Tu vois un numéro de fixe sur une enseigne ? Son début te "
           "place sur la carte. Zéro un Paris et l'Île-de-France. "
           "Zéro quatre le sud-est. Un simple numéro et tu sais déjà "
           "dans quel quart du pays tu es."),
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dossier", required=True)
    ap.add_argument("--whisper-cache", default=None)
    ap.add_argument("--sans-asr", action="store_true",
                    help="réutiliser les transcriptions de robot-scores.json")
    args = ap.parse_args()
    dossier = Path(args.dossier)
    avant = json.loads((dossier / "robot-scores.json").read_text(encoding="utf-8"))
    lignes = []
    for nom, ancien in sorted(avant.items()):
        langue = ancien["lang"]
        kw = ({"transcription": ancien["transcript"]} if args.sans_asr else
              {"asr": True, "whisper_local_only": True,
               "whisper_download_root": args.whisper_cache})
        r = scorer(dossier / nom, TEXTES[langue], langue=langue, **kw)
        lignes.append((nom, ancien["score"]["total"], r))
    lignes.sort(key=lambda t: -t[2]["score"])
    print("| # | Échantillon | Avant | Après | Débit | Pauses | Contour | Voix | Intell. | WER | Verdict |")
    print("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for i, (nom, vieux, r) in enumerate(lignes, 1):
        c = r["composantes"]
        print(f"| {i} | {nom} | {vieux} | {r['score']:.1f} | {c['debit']:.0f} | "
              f"{c['pauses']:.0f} | {c['contour']:.0f} | {c['voix']:.0f} | "
              f"{c.get('intelligibilite', 0):.0f} | {r['wer']:.3f} | {r['verdict']} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

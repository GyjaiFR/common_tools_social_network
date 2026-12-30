"""Score composite 0–100 du vérificateur robot.

Cinq composantes, chacune notée par des bandes cibles (trapezoidales)
documentées ci-dessous. Les bandes et pondérations sont calibrées sur
les labels d'écoute humaine du casting du 2026-12-30 (voir README) :
- préférée nettement : Kokoro af_heart lent (EN, speed 0,85) ;
- pas aimées du tout : bf_emma, ff_siwis lent, gilles ;
- rejetées avant : Piper ljspeech (EN), Piper siwis (FR).
Aucune règle ne référence un nom de fichier, un moteur ou une voix :
seules les métriques du signal et du texte attendu comptent.
"""
from __future__ import annotations

# Pondérations avec ASR. Sans ASR, renormalisées sur les 4 autres
# composantes et le verdict est marqué provisoire.
# Pondération recalibrée 2026-12-30 sur les statistiques de parole
# humaine expressive (voir README) : prosodie forte, qualité spectrale
# faible (HNR/jitter non transférables en seuils absolus).
POIDS = {
    "debit": 0.16,
    "pauses": 0.24,
    "contour": 0.30,
    "voix": 0.14,
    "intelligibilite": 0.16,
}

# Débit présentateur enthousiaste : global 155–190 mots/min (pauses
# incluses), articulation 4,3–5,4 syll/s. Phrases courtes scriptées et
# pauses marquées abaissent le global : bande élargie vers le bas.
DEBIT_GLOBAL_CIBLE = {"en": (140, 190), "fr": (150, 200)}
DEBIT_NET_CIBLE = {"en": (165, 220), "fr": (180, 235)}
DEBIT_DEFAUT = (140, 200)


def _band(x: float, lo: float, hi: float, pente: float) -> float:
    """100 dans [lo, hi], décroissance linéaire de `pente` points/unité dehors."""
    if lo <= x <= hi:
        return 100.0
    d = lo - x if x < lo else x - hi
    return max(0.0, 100.0 - pente * d)


def _moyenne(paires: list[tuple[float, float]]) -> float:
    return sum(s * w for s, w in paires) / sum(w for _, w in paires)


def composantes(m: dict, langue: str, wer: float | None) -> dict[str, float]:
    glo, ghi = DEBIT_GLOBAL_CIBLE.get(langue, DEBIT_DEFAUT)
    nlo, nhi = DEBIT_NET_CIBLE.get(langue, (170, 230))
    debit = _moyenne([
        (_band(m["mots_par_min_total"], glo, ghi, 1.2), 0.55),
        (_band(m["mots_par_min_parles"], nlo, nhi, 1.0), 0.45),
    ])

    # Pauses : alignement sur la ponctuation (le défaut n°1 signalé à
    # l'écoute : phrases enchaînées sans pause, ou fragmentées par des
    # micro-pauses internes), durée moyenne, part de silence.
    ecart = abs(m["pauses_longues"] - m["pauses_attendues"])
    pauses = _moyenne([
        (max(0.0, 100 - 22 * ecart), 0.45),
        (_band(m["micro_pauses_par_phrase"], 0, 0.4, 45), 0.25),
        (_band(m["pause_moyenne_s"], 0.35, 0.8, 160) if m["pauses_longues"] else 0.0, 0.15),
        (_band(m["ratio_silence"], 0.08, 0.25, 220), 0.10),
        # Variabilité des pauses : distribution humaine large (CV>=30 %).
        (_band(m.get("pause_cv", 0), 0.25, 1.2, 160) if m["pauses_longues"] >= 2 else 70.0, 0.05),
    ])

    # Contour prosodique : expressivité F0 (une voix plate est le marqueur
    # « robot » le plus audible), chute finale de phrase, déclinaison,
    # reset entre phrases. Trop d'étendue = instable/erratique.
    contour = _moyenne([
        # SD F0 humaine expressive 1,8–3,2 st ; p90-p10 5–9 st.
        (_band(m.get("f0_ecart_type_demi_tons", 0), 1.8, 3.2, 55), 0.24),
        (_band(m.get("f0_p90_p10_demi_tons", 0), 5.0, 9.0, 28), 0.18),
        (_band(m.get("contour_etendue_mediane_demi_tons", 0), 5.0, 9.0, 30), 0.14),
        (_band(m.get("chute_finale_mediane_demi_tons", 0), 0.8, 3.8, 30), 0.12),
        # Intensité relative : SD 3–6 dB chez l'humain expressif.
        (_band(m.get("intensite_sd_db", 0), 3.0, 6.0, 30), 0.08),
        (_moyenne([
            (_band(m.get("declinaison_mediane_demi_tons_s", 0), -7, -1, 25), 0.6),
            (100 * m.get("part_declins_negatifs", 0), 0.4),
        ]), 0.15),
        (_band(m.get("reset_mediane_demi_tons", 0), 2.0, 6.0, 25), 0.09),
    ])

    # Qualité de voix (proxys spectraux du timbre) : harmonicité (HNR,
    # CPP — trop périodique = bourdonnement synthétique), dureté
    # spectrale (inclinaison trop plate, ZCR élevé, crête spectrale,
    # formants trop étroits = voix métallique), dynamique spectrale et
    # d'énergie (trop figée = robot), attaque de phrase abrupte.
    voix = _moyenne([
        # HNR relatif seulement (11–26 dB selon système) : bande large.
        (_band(m.get("hnr_median_db", 0), 3.5, 9.0, 18), 0.08),
        (_band(m.get("inclinaison_spectrale_mediane", -3), -2.15, -1.65, 260), 0.15),
        (_band(m.get("zcr_median", 0), 0.025, 0.05, 3200), 0.12),
        (_band(m.get("flux_spectral_median", 0), 0.048, 0.068, 5000), 0.12),
        (_band(m.get("energie_cv", 0), 0.34, 0.56, 300), 0.09),
        (_band(m.get("cpp_median", 0), 0.17, 0.24, 500), 0.06),
        (_band(m.get("attaque_phrase_mediane", 0), 0.3, 0.8, 100), 0.12),
        (_band(m.get("crete_spectrale_mediane", 0), 35, 55, 3.5), 0.08),
        (_band(m.get("largeur_formants_mediane_hz", 0), 650, 950, 0.25), 0.12),
    ])

    out = {"debit": debit, "pauses": pauses, "contour": contour, "voix": voix}
    if wer is not None:
        out["intelligibilite"] = max(0.0, 100 - 180 * wer)
    return {k: round(v, 1) for k, v in out.items()}


def score_total(comp: dict[str, float]) -> float:
    poids = {k: POIDS[k] for k in comp}
    return round(sum(comp[k] * poids[k] for k in comp) / sum(poids.values()), 1)


def verdict(score: float, m: dict, wer: float | None, seuil: float) -> tuple[str, list[str]]:
    """Verdict + rejets durs (indépendants du score)."""
    rejets = []
    if wer is not None and wer > 0.30:
        rejets.append(f"WER {wer:.2f} > 0,30 (texte mal prononcé/inintelligible)")
    if m["mots_par_min_parles"] > 230:
        rejets.append(f"débit {m['mots_par_min_parles']} mots/min > 230")
    if m["phrases_attendues"] > 3 and m["pause_max_s"] < 0.3:
        rejets.append("aucune pause >= 0,3 s sur un texte de plus de 3 phrases")
    if m.get("trames_voisees", 0) < 20:
        rejets.append("signal trop faible ou non voisé pour être évalué")
    if rejets or score < 65:
        return "rejete", rejets
    if score >= seuil:
        return "accepte", rejets
    return "ecoute_humaine", rejets

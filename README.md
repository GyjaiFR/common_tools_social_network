# Common Tools Social Network

Base commune d'outils pour tous les projets de contenu réseaux sociaux
(un repo par projet, les outils transverses ici, réutilisés par chaque
compte plutôt que dupliqués).

Premier outil : le **vérificateur « robot »**, qui score chaque
génération TTS avant usage et rejette/régénère sous le seuil — sans
remplacer l'écoute humaine finale. Les **profils de voix par projet**
vivent dans [`profils.yaml`](profils.yaml) : une voix par contenu,
avec moteur, réglages, licence et seuil propre.

Deuxième outil : la **prononciation des mots étrangers dans leur
langue** (`atelier_commun.prononciation`, voir plus bas) — règle
validée à l'écoute par Jean-Guy le 2026-12-30, à appliquer à chaque
projet de contenu dès qu'un mot étranger est prononcé.

Outils à venir dans cette base commune : génération de sous-titres,
contrôle des licences d'images et attributions, descriptions et
hashtags, réponses aux commentaires, statistiques des comptes.

(Le paquet Python interne garde le nom `atelier_commun` et la CLI
`atelier` pour l'instant.)

Aucun audio ni modèle n'est commité dans ce repo.

## Installation

```bash
pip install -e .            # librairie + CLI (numpy, soundfile, PyYAML)
pip install -e '.[asr]'     # + faster-whisper pour l'intelligibilité
pip install -e '.[prononciation]'  # + phonémiseur espeak-ng (piper-tts)
# ou sans installation : PYTHONPATH=src python3 -m atelier_commun ...
```

## Usage

```bash
atelier robot-check audio.wav --texte "Spain or Portugal? Spain." \
    --langue en --asr
atelier robot-check audio.wav --texte "..." --profil geoguessr --asr
```

Sortie JSON sur stdout : `score` (0–100), `verdict`
(`accepte` / `ecoute_humaine` / `rejete`), `composantes`, `metriques`,
`wer`, `rejets_durs`, `avertissements`. Code de sortie : **0** accepté,
**1** sous le seuil (écoute humaine ou rejet), **2** erreur.

En librairie, depuis chaque repo de projet :

```python
from atelier_commun.robot_check import scorer
r = scorer("audio.wav", texte="...", langue="en", seuil=88, asr=True)
if r["verdict"] != "accepte":
    regenerer()  # pauses plus longues, vitesse réduite, redécoupage…
```

**ASR optionnelle, dégradation propre** : avec `--asr`, faster-whisper
(modèle `base` par défaut, CPU int8) transcrit et le WER vs texte
attendu entre dans le score. Si faster-whisper est absent ou le modèle
indisponible (pas de réseau : `--whisper-local-only` interdit tout
téléchargement), le score est calculé sans intelligibilité, poids
renormalisés, verdict marqué **provisoire** dans `avertissements`.
Une transcription externe peut être fournie (`--transcription`, ou
`transcription=` en librairie).

**Seuils** : accepté ≥ seuil (défaut 75, ou `seuil_robot` du profil),
écoute humaine obligatoire entre 65 et le seuil, rejet < 65.
Rejets durs quel que soit le score : WER > 0,30, débit parlé
> 230 mots/min, aucune pause ≥ 0,3 s sur un texte de plus de 3 phrases,
signal non voisé.

## Prononciation des mots étrangers (outil transverse)

**Règle, validée à l'écoute par Jean-Guy le 2026-12-30** (pilote
GeoGuessr Espagne/Portugal) : un mot étranger prononcé par la voix
principale doit l'être **dans sa langue**, pas à la manière de la
langue principale — calle/rua/salida/saída dits « à l'anglaise »
sonnaient bizarrement, basculés en espagnol/portugais c'est validé.
« Ça sera à garder à chaque fois selon ce qu'on fait, la
prononciation c'est important. » Donc : **à appliquer à chaque projet
de contenu, dès qu'un mot étranger est prononcé.**

Le mécanisme générique vit ici (`src/atelier_commun/prononciation.py`) :
phonémisation espeak basculée dans la langue du mot pour les mots du
lexique, phonèmes injectés dans la clause de la langue principale,
même voix TTS. Chaque projet fournit et étend **son lexique**
(mot → voix espeak) au fil de ses contenus ; le format et la
validation du lexique sont communs (`validate_lexicon`,
`merge_lexicons`).

```python
from atelier_commun.prononciation import phonemize_mixed

# Lexique du projet (ex. GeoGuessr, étendu au fil des tips)
LEXIQUE = {"calle": "es", "salida": "es", "rua": "pt", "saída": "pt"}
phonemes = phonemize_mixed("Calle and salida.", "en-us", LEXIQUE)
```

Sans mot étranger connu, le résultat est identique à une
phonémisation espeak simple dans la langue principale. Prérequis :
le modèle TTS doit couvrir les phonèmes produits dans ses tokens
(vérifié pour le Kokoro multi-langue : ʎ, ð, ʁ, ɐ…). Limite assumée :
timbre et intonation de la voix principale conservés, seule la
prononciation des mots bascule — à valider à l'oreille à chaque
nouvelle langue. Phonémiseur : `piper_phonemize` si installé, sinon
le phonémiseur espeak-ng de piper-tts (extra `[prononciation]`), ou
phonémiseur injectable du projet.

Consommation par les projets : import direct si le paquet est
installé, sinon découverte du dossier du projet commun
(`ATELIER_COMMUN_HOME`, `~/workspace/atelier-commun`…) comme pour le
vérificateur robot, avec repli local synchronisé documenté quand le
projet doit rester autonome (voir `tts.py` de geoguessr_tips).

## Ce qui est mesuré

Cinq composantes, chacune notée 0–100 par bandes cibles documentées
dans `src/atelier_commun/robot_check/scoring.py` :

| Composante | Poids | Métriques |
|---|---:|---|
| Débit | 10 % | mots/min sur la durée parlée (cible posée : 135–165 EN, 150–185 FR) |
| Pauses | 20 % | **alignement sur la ponctuation** : pauses ≥ 0,15 s vs phrases attendues, micro-pauses internes (fragmentation), durée moyenne, part de silence |
| Contour | 26 % | expressivité F0 (IQR en demi-tons, étendue par phrase), chute finale, déclinaison, reset entre phrases — trop plat = robot, trop erratique = instable |
| Voix | 28 % | proxys spectraux du timbre : HNR, CPP, inclinaison spectrale, ZCR, crête spectrale, largeur des formants (LPC), flux spectral, dynamique d'énergie, attaque de phrase |
| Intelligibilité | 16 % | WER ASR vs texte attendu (si ASR disponible) |

## Calibration sur l'écoute humaine (2026-12-30)

Le prototype initial classait `piper-kristin` 1er (88) et la voix
retenue à l'écoute seulement 7e. Le vérificateur a été recalibré sur
les **labels d'écoute de Jean-Guy** après audition des 18 échantillons
du casting (même texte par langue, phrases synthétisées séparément,
pauses explicites 0,4–0,6 s) :

- **nettement préférée** : Kokoro `af_heart` lent (EN, speed 0,85) ;
- **pas aimées du tout** : `bf_emma`, `ff_siwis` lent, `gilles` ;
- **rejetées avant** : Piper `ljspeech` (EN), Piper `siwis` (FR).

Méthode : exploration de métriques candidates sur les 18 échantillons,
rétention de celles qui discriminent réellement dans le sens des
labels, bandes et pondérations ajustées en conséquence. **Aucune règle
ne référence un nom de fichier, un moteur ou une voix** — uniquement
le signal et le texte attendu. Écartées après test car non
discriminantes ou trop fragiles : corrélation des contours entre
phrases, accentuation mots pleins/mots-outils via alignement ASR,
confiance ASR, et tout ce qui identifierait le moteur (fréquence
d'échantillonnage, bande passante) plutôt que la qualité.

Ce qui fait gagner `af_heart` lent : pauses exactement alignées sur la
ponctuation (6/6, 2 micro-pauses), contour le plus expressif sans
excès (IQR F0 4,95 demi-tons, étendue médiane 8,6, chute finale,
déclinaison et resets réguliers), débit posé (164 mots/min parlés
contre 174 en version normale), et les proxys de timbre les plus
« doux » du casting (inclinaison spectrale, ZCR, formants larges,
attaque de phrase progressive). `bf_emma` est pénalisée par un contour
plat (IQR 3,57) et un timbre plus dur ; `ff_siwis` lent et `gilles`
par la fragmentation (pauses en trop vs phrases, micro-pauses), le
débit FR rapide et, pour `gilles`, l'absence de déclinaison/reset.

Classement complet (ASR faster-whisper base locale ; « avant » =
prototype, échelles différentes, seul le classement compte) —
reproductible avec `scripts/calibrer_casting.py` :

| # | Échantillon | Avant | Après | Débit | Pauses | Contour | Voix | Intell. | WER | Verdict* |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | kokoro-af_heart-en-lent.wav | 77 | 95.6 | 100 | 100 | 100 | 100 | 72 | 0.154 | accepte |
| 2 | kokoro-af_heart-en.wav | 76 | 94.3 | 87 | 100 | 100 | 100 | 72 | 0.154 | accepte |
| 3 | kokoro-am_michael-en.wav | 78 | 91.4 | 100 | 93 | 100 | 90 | 72 | 0.154 | accepte |
| 4 | kokoro-bf_emma-en.wav | 87 | 89.3 | 100 | 100 | 83 | 86 | 86 | 0.077 | accepte |
| 5 | piper-alba-en.wav | 82 | 85.5 | 90 | 59 | 98 | 92 | 86 | 0.077 | accepte |
| 6 | piper-ljspeech-en-reference.wav | 80 | 85.2 | 100 | 80 | 99 | 70 | 86 | 0.077 | accepte |
| 7 | piper-jenny_dioco-en.wav | 73 | 83.0 | 79 | 80 | 92 | 88 | 65 | 0.192 | accepte |
| 8 | piper-gilles-fr.wav | 83 | 79.9 | 89 | 45 | 92 | 86 | 87 | 0.070 | accepte |
| 9 | piper-kristin-en.wav | 88 | 76.4 | 100 | 75 | 60 | 82 | 79 | 0.115 | accepte |
| 10 | kokoro-ff_siwis-fr-lent.wav | 76 | 76.0 | 69 | 64 | 83 | 86 | 66 | 0.186 | accepte |
| 11 | kokoro-ff_siwis-fr.wav | 68 | 75.8 | 55 | 78 | 79 | 87 | 62 | 0.209 | accepte |
| 12 | kokoro-bm_george-en.wav | 70 | 75.6 | 97 | 87 | 52 | 83 | 72 | 0.154 | accepte |
| 13 | piper-joe-en.wav | 77 | 73.9 | 76 | 48 | 91 | 68 | 86 | 0.077 | ecoute_humaine |
| 14 | piper-upmc1-fr.wav | 72 | 72.6 | 47 | 53 | 84 | 94 | 58 | 0.233 | ecoute_humaine |
| 15 | piper-siwis-fr-reference.wav | 62 | 70.4 | 69 | 45 | 85 | 95 | 37 | 0.349 | rejete |
| 16 | piper-upmc0-fr.wav | 77 | 64.6 | 82 | 39 | 54 | 87 | 62 | 0.209 | rejete |
| 17 | pocket-alba-en.wav | 30 | 48.2 | 0 | 76 | 18 | 72 | 52 | 0.269 | rejete |
| 18 | piper-mls-fr.wav | 64 | 44.3 | 68 | 30 | 37 | 78 | 0 | 1.163 | rejete |

\* verdict au seuil par défaut (75). Au seuil du profil `geoguessr`
(88), seuls les 4 premiers passent ; `gilles` (79,9), `ff_siwis` lent
(76,0) et `siwis` (70,4, rejet dur WER) sont écartés.

### Le cas ljspeech, en toute honnêteté

Objectif affiché : `ljspeech` et `siwis` en bas du classement.
`siwis` y est (15e, rejetée). **`ljspeech` n'y est pas : 6e, 85,2**,
et nous n'avons pas trouvé de moyen honnête de l'y mettre. Ses
composantes : débit 100, pauses 80, contour 99, voix 70,
intelligibilité 86. Le rejet initial visait une rendition sans pauses,
enchaînée trop vite ; l'échantillon du casting, synthétisé phrase par
phrase avec pauses et rythme posé, a corrigé exactement ces défauts —
sa prosodie mesurée est réellement bonne. Ne reste que le timbre, que
les proxys spectraux pénalisent (voix 70, la plus basse du haut du
classement : inclinaison spectrale la plus plate, ZCR le plus élevé,
formants étroits, attaque abrupte), mais pas assez pour compenser le
reste sans pondérations absurdes qui casseraient le reste du
classement et pénaliseraient toute voix naturelle claire. Le score
dit donc : « prosodie et intelligibilité bonnes, timbre suspect » —
c'est à l'écoute humaine de trancher, et elle l'a fait. Si un jour un
modèle de qualité prédite à licence commerciale compatible (type
UTMOS) est adopté, c'est là qu'il faudra regarder.

## Recalibration sur statistiques de parole humaine (2026-12-30)

Bandes et pondérations réalignées sur la littérature de prosodie
(rapport `stats-parole-humaine.md`, projet GeoGuessr) : débit global
présentateur 155–190 mots/min et articulation 4,3–5,4 syll/s
(Jacewicz et al. 2010 ; Yuan et al. 2006, Switchboard ; news
~204 mots/min), pauses de frontière médianes 350–800 ms et silence
interne 8–18 % (Campione & Véronis 2002), SD F0 expressive
1,8–3,2 demi-tons et étendue p90−p10 5–9 st (Traunmüller &
Eriksson 1995), reset inter-phrases +2 à +6 st, SD d'intensité
3–6 dB, allongement final +23 % contrôlé à ~+50 % brut (Seifart
et al. 2021). Conséquences : la bande de débit ne pénalise plus un
rythme humain (l'ancienne cible 135–165 mots/min nets était trop
lente), nouvelles métriques SD/p90−p10 F0, SD d'intensité et CV des
pauses, poids de la composante spectrale réduit (0,28 → 0,14 ; HNR
en relatif seulement, 11–26 dB selon le système d'analyse) au profit
du contour, des pauses et du débit. Contrôle sur les labels de
Jean-Guy : af_heart lente 96,0 (sommet), bf_emma 92,8, Piper
ljspeech rejetée 75,9. Aucun corpus public ne correspond exactement
au style « présentatrice enthousiaste vidéo courte » : bornes
extrapolées, à resserrer sur 3–5 références humaines du style visé.
Note génération : nos pauses imposées quasi identiques donnent un CV
de pauses ~0,05, très sous la variabilité humaine (≥0,30) — varier
les pauses à la synthèse est le prochain gain d'humanité.

## Limites

- Le score mesure des **proxys** (débit, pauses, contour, spectre),
  pas le timbre ni l'émotion perçus. Une voix peut scorer haut et
  sonner faux (ljspeech ci-dessus), ou être pénalisée pour une
  brillance naturelle. **L'écoute humaine reste souveraine**, surtout
  au changement de voix ou de moteur.
- Calibration sur **18 échantillons, un auditeur, un texte par
  langue** : les bandes sont un point de départ, à réajuster quand de
  nouveaux labels d'écoute arriveront (nouveaux castings, productions).
- ASR `base` se trompe sur les mots étrangers (calle/rua : WER 0,154
  pour af_heart malgré une prononciation correcte) et les nombres
  français. L'intelligibilité est donc pondérée modestement ; un
  modèle plus gros ou une transcription de référence peuvent aider.
- Cibles de débit définies pour EN/FR ; autre langue = cible par
  défaut, à calibrer.
- Échantillons courts (< ~5 s, une seule phrase) : pauses/contour peu
  informatifs, score à interpréter avec prudence.
- Seuils et bandes pensés pour de la narration posée type vidéo
  courte, pas pour du dialogue ou de la lecture rapide.

## Profils de voix

[`profils.yaml`](profils.yaml) : un profil par projet (moteur, voix,
langue, speed, pauses, licence/attribution, seuil robot).
`geoguessr` = Kokoro `af_heart`, speed 0,85, pauses 0,4–0,6 s,
Apache-2.0, seuil 88. `geoguessr-fr` est marqué **à recaster**
(aucune voix FR validée à l'écoute). Emplacements commentés pour les
autres projets.

## Tests

```bash
python -m unittest discover -s tests   # ou pytest
```

Audio synthétique uniquement, aucun réseau ni modèle requis.

## Structure

```
pyproject.toml
profils.yaml
src/atelier_commun/
  cli.py                  # atelier robot-check …
  prononciation.py        # mots étrangers phonémisés dans leur langue
  robot_check/
    __init__.py           # scorer() — API librairie
    metrics.py            # segmentation, F0, spectre, WER
    scoring.py            # bandes, pondérations, verdicts, rejets durs
    asr.py                # faster-whisper optionnel, dégradation propre
scripts/calibrer_casting.py
tests/
```

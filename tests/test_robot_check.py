"""Tests unitaires — audio synthétique, aucun réseau, aucun modèle."""
import json
import math
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from atelier_commun.cli import charger_profil  # noqa: E402
from atelier_commun.robot_check import scorer, word_error_rate  # noqa: E402
from atelier_commun.robot_check.metrics import sentences, tokenize  # noqa: E402

SR = 22050
TEXTE = "Spain or Portugal? You have three seconds. Spain. Portugal."


def ecrire_wav(path, x, sr=SR):
    pcm = (np.clip(x, -1, 1) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def voix_synthetique(phrases=4, pause=0.5, f0_base=190.0, monotone=False,
                     duree_phrase=1.15):
    """Signal harmonique avec contour F0 descendant par phrase + pauses."""
    morceaux = []
    for i in range(phrases):
        t = np.arange(int(duree_phrase * SR)) / SR
        if monotone:
            f0 = np.full_like(t, f0_base)
        else:
            # montée puis chute finale, reset à chaque phrase
            f0 = f0_base * 2 ** ((4.0 * np.sin(np.pi * t / duree_phrase)
                                  - 4.5 * (t / duree_phrase) ** 2
                                  + 0.8 * np.sin(2 * np.pi * 3 * t)) / 12)
        phase = 2 * np.pi * np.cumsum(f0) / SR
        env = np.minimum(1, t / 0.15) * np.minimum(1, (duree_phrase - t) / 0.2)
        rng = np.random.default_rng(42 + i)
        sig = sum(np.sin(k * phase) / k ** 1.1 for k in range(1, 16))
        sig += 0.08 * rng.standard_normal(len(t))  # souffle
        # légère modulation d'amplitude type syllabes
        sig *= env * (0.65 + 0.35 * np.sin(2 * np.pi * 4 * t))
        morceaux.append(0.5 * sig)
        if i < phrases - 1:
            morceaux.append(np.zeros(int(pause * SR)))
    return np.concatenate(morceaux)


class TestTexte(unittest.TestCase):
    def test_phrases_et_mots(self):
        self.assertEqual([len(p) for p in sentences(TEXTE)], [3, 4, 1, 1])
        self.assertEqual(tokenize("l'Île-de-France, sud-est !"),
                         ["l'île-de-france", "sud-est"])

    def test_pauses_attendues_incluent_virgules(self):
        # Frontières de phrase + pauses internes de ponctuation.
        from atelier_commun.robot_check.metrics import analyze
        sig = voix_synthetique(phrases=2)
        m = analyze(sig, SR, "Clue one, the word. Calle, keep it.")
        self.assertEqual(m["pauses_attendues"], 1 + 2)

    def test_wer(self):
        self.assertEqual(word_error_rate("Spain or Portugal", "spain or portugal"), 0)
        self.assertAlmostEqual(word_error_rate("un deux trois quatre", "un deux trois"), 0.25)
        self.assertEqual(word_error_rate("Zéro un Paris", "zero un paris"), 0)


class TestScore(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _score(self, x, **kw):
        p = self.dir / "a.wav"
        ecrire_wav(p, x)
        return scorer(p, TEXTE, langue="en", **kw)

    def test_voix_expressive_avec_pauses_mieux_que_monotone_sans_pauses(self):
        bon = self._score(voix_synthetique(), transcription=TEXTE)
        robot = self._score(voix_synthetique(pause=0.0, monotone=True,
                                             duree_phrase=0.7),
                            transcription=TEXTE)
        self.assertGreater(bon["score"], robot["score"] + 15)
        self.assertEqual(bon["metriques"]["pauses_longues"], 3)
        self.assertEqual(bon["metriques"]["pauses_attendues"], 3)
        self.assertIn("aucune pause", " ".join(robot["rejets_durs"]))
        self.assertEqual(robot["verdict"], "rejete")

    def test_sans_asr_verdict_provisoire_documente(self):
        r = self._score(voix_synthetique())
        self.assertIsNone(r["wer"])
        self.assertNotIn("intelligibilite", r["composantes"])
        self.assertTrue(any("provisoire" in a for a in r["avertissements"]))

    def test_transcription_fournie_calcule_wer(self):
        r = self._score(voix_synthetique(), transcription="Spain or Portugal")
        self.assertGreater(r["wer"], 0.3)
        self.assertEqual(r["verdict"], "rejete")  # rejet dur WER

    def test_silence_rejete(self):
        r = self._score(np.zeros(SR * 3), transcription=TEXTE)
        self.assertEqual(r["verdict"], "rejete")

    def test_fichier_absent(self):
        with self.assertRaises(FileNotFoundError):
            scorer(self.dir / "absent.wav", TEXTE)

    def test_seuil(self):
        r = self._score(voix_synthetique(), transcription=TEXTE, seuil=99.9)
        self.assertNotEqual(r["verdict"], "accepte")


class TestCliEtProfils(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.audio = self.dir / "a.wav"
        ecrire_wav(self.audio, voix_synthetique())
        self.racine = Path(__file__).resolve().parents[1]

    def tearDown(self):
        self.tmp.cleanup()

    def _cli(self, *args):
        env = {"PYTHONPATH": str(self.racine / "src"), "PATH": "/usr/bin:/bin"}
        return subprocess.run(
            [sys.executable, "-m", "atelier_commun", "robot-check",
             str(self.audio), "--texte", TEXTE, *args],
            capture_output=True, text=True, env=env, cwd=self.racine)

    def test_cli_json_et_code_sortie(self):
        ok = self._cli("--transcription", TEXTE, "--seuil", "10")
        self.assertEqual(ok.returncode, 0, ok.stderr)
        data = json.loads(ok.stdout)
        self.assertIn("score", data)
        self.assertEqual(data["verdict"], "accepte")
        ko = self._cli("--transcription", TEXTE, "--seuil", "99.9")
        self.assertEqual(ko.returncode, 1)

    def test_cli_profil_geoguessr(self):
        r = self._cli("--profil", "geoguessr", "--transcription", TEXTE)
        data = json.loads(r.stdout)
        self.assertEqual(data["profil"], "geoguessr")
        self.assertEqual(data["seuil"], 88)
        self.assertEqual(data["langue"], "en")

    def test_profils_yaml(self):
        profil = charger_profil("geoguessr", self.racine / "profils.yaml")
        self.assertEqual(profil["voix"], "af_heart")
        self.assertEqual(profil["speed"], 0.90)
        self.assertEqual(profil["licence"], "Apache-2.0")
        fr = charger_profil("geoguessr-fr", self.racine / "profils.yaml")
        self.assertEqual(fr["statut"], "a_recaster")
        with self.assertRaises(RuntimeError):
            charger_profil("inexistant", self.racine / "profils.yaml")


if __name__ == "__main__":
    unittest.main()

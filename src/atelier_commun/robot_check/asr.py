"""ASR optionnelle (faster-whisper) pour le WER vs texte attendu.

Dégradation propre : si faster-whisper n'est pas installé ou si le modèle
ne peut pas être chargé (pas de réseau, cache absent…), on retourne
(None, raison) et le score est calculé sans intelligibilité, marqué
provisoire. Aucun téléchargement n'est tenté si `local_only=True`.
"""
from __future__ import annotations

import numpy as np


def transcrire(x: np.ndarray, sr: int, langue: str,
               modele: str = "base", local_only: bool = False,
               download_root: str | None = None) -> tuple[str | None, str | None]:
    """Retourne (transcription, None) ou (None, raison_de_l_absence)."""
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        return None, ("faster-whisper non installé "
                      "(pip install 'atelier-commun[asr]')")
    try:
        model = WhisperModel(modele, device="cpu", compute_type="int8",
                             download_root=download_root,
                             local_files_only=local_only)
    except Exception as exc:  # modèle absent, réseau coupé, etc.
        return None, f"modèle Whisper « {modele} » indisponible : {exc}"
    if sr != 16000:
        x16 = np.interp(np.arange(0, len(x), sr / 16000),
                        np.arange(len(x)), x).astype(np.float32)
    else:
        x16 = x.astype(np.float32)
    segments, _info = model.transcribe(x16, language=langue, beam_size=1)
    return " ".join(s.text for s in segments).strip(), None

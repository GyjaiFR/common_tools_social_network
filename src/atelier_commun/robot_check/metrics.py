"""Métriques acoustiques et prosodiques du vérificateur « robot ».

Aucune métrique ne dépend du nom de fichier, du moteur ou de la voix :
tout est calculé à partir du signal et du texte attendu. Les métriques
sont des proxys (débit, pauses, contour F0, qualité de voix spectrale),
pas une mesure du timbre perçu — voir README, section Limites.
"""
from __future__ import annotations

import re
import unicodedata
import wave
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------- texte

_TOKEN_RE = re.compile(r"[0-9a-zà-öø-ÿ]+(?:['’-][0-9a-zà-öø-ÿ]+)*", re.IGNORECASE)
_SENTENCE_RE = re.compile(r"[^.!?…]+[.!?…]*")


def tokenize(texte: str) -> list[str]:
    return _TOKEN_RE.findall(texte.lower())


def sentences(texte: str) -> list[list[str]]:
    """Découpe le texte attendu en phrases (ponctuation . ! ? …)."""
    out = []
    for chunk in _SENTENCE_RE.findall(texte):
        words = tokenize(chunk)
        if words:
            out.append(words)
    return out or [tokenize(texte)]


def normalize_words(texte: str) -> list[str]:
    s = unicodedata.normalize("NFKD", texte.lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.findall(r"[a-z0-9]+", s)


def word_error_rate(reference: str, hypothese: str) -> float:
    r, h = normalize_words(reference), normalize_words(hypothese)
    if not r:
        return 0.0 if not h else 1.0
    d = np.zeros((len(r) + 1, len(h) + 1), dtype=int)
    d[:, 0] = range(len(r) + 1)
    d[0, :] = range(len(h) + 1)
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1,
                          d[i - 1, j - 1] + (r[i - 1] != h[j - 1]))
    return float(d[len(r), len(h)] / len(r))


# ---------------------------------------------------------------- audio

def load_audio(path: str | Path) -> tuple[np.ndarray, int]:
    """Charge un fichier audio en mono float64. WAV via la stdlib,
    autres formats (mp3, flac, ogg…) via soundfile si installé."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"fichier audio introuvable : {path}")
    try:
        import soundfile as sf

        x, sr = sf.read(str(path), always_2d=False)
        x = np.asarray(x, dtype=np.float64)
        if x.ndim > 1:
            x = x.mean(axis=1)
        return x, int(sr)
    except ImportError:
        pass
    if path.suffix.lower() != ".wav":
        raise RuntimeError(
            "soundfile n'est pas installé : seul le WAV PCM est lisible "
            "(pip install soundfile pour mp3/flac/ogg)")
    with wave.open(str(path), "rb") as w:
        sr, n_ch, width, n = (w.getframerate(), w.getnchannels(),
                              w.getsampwidth(), w.getnframes())
        raw = w.readframes(n)
    dtype = {1: np.uint8, 2: np.int16, 4: np.int32}.get(width)
    if dtype is None:
        raise RuntimeError(f"WAV {width * 8} bits non supporté sans soundfile")
    x = np.frombuffer(raw, dtype=dtype).astype(np.float64)
    if width == 1:
        x = (x - 128) / 128.0
    else:
        x /= float(2 ** (8 * width - 1))
    if n_ch > 1:
        x = x.reshape(-1, n_ch).mean(axis=1)
    return x, sr


# ------------------------------------------------------------ segmentation

def _frame_rms(x: np.ndarray, sr: int, hop_s: float = 0.01) -> np.ndarray:
    hop = max(1, int(sr * hop_s))
    n = len(x) // hop
    if n == 0:
        return np.zeros(0)
    return np.sqrt(np.mean(x[: n * hop].reshape(n, hop) ** 2, axis=1))


def segment_speech(x: np.ndarray, sr: int) -> dict:
    """Segments parlés séparés par des silences >= 0,15 s.

    x est supposé normalisé en crête à 1,0. Retourne segments, pauses
    longues internes (>= 0,15 s, entre première et dernière parole) et
    micro-pauses internes (0,04–0,15 s : hésitations/fragmentation).
    """
    rms = _frame_rms(x, sr)
    silent = rms < 0.017
    runs: list[tuple[bool, float, float]] = []
    start = 0
    for i in range(1, len(silent) + 1):
        if i == len(silent) or silent[i] != silent[start]:
            runs.append((bool(silent[start]), start * 0.01, i * 0.01))
            start = i
    segs: list[list[float]] = []
    cur: list[float] | None = None
    long_pauses: list[tuple[float, float]] = []
    for sil, a, b in runs:
        if sil and b - a >= 0.15:
            if cur:
                segs.append(cur)
                cur = None
            long_pauses.append((a, b))
        elif not sil:
            cur = [a, b] if cur is None else [cur[0], b]
        elif cur:
            cur[1] = b
    if cur:
        segs.append(cur)
    segs = [s for s in segs if s[1] - s[0] >= 0.08]
    if not segs:
        return {"segments": [], "pauses_longues": [], "micro_pauses": 0}
    debut, fin = segs[0][0], segs[-1][1]
    internes = [(a, b) for a, b in long_pauses if a > debut + 0.05 and b < fin - 0.05]
    micro = _micro_pauses(x, sr, debut, fin)
    return {"segments": [(a, b) for a, b in segs],
            "pauses_longues": [b - a for a, b in internes],
            "micro_pauses": micro}



def _micro_pauses(x: np.ndarray, sr: int, debut: float, fin: float) -> int:
    """Silences internes de 0,04–0,15 s, RMS en fenêtre de 40 ms / pas 10 ms."""
    frame, hop = int(sr * 0.04), int(sr * 0.01)
    if len(x) < frame:
        return 0
    idx = np.arange(0, len(x) - frame, hop)
    rms = np.array([np.sqrt(np.mean(x[i:i + frame] ** 2)) for i in idx])
    silent = rms < 0.017
    count, start = 0, 0
    for i in range(1, len(silent) + 1):
        if i == len(silent) or silent[i] != silent[start]:
            if silent[start]:
                a, b = start * 0.01, i * 0.01
                if 0.04 <= b - a < 0.15 and a > debut and b < fin:
                    count += 1
            start = i
    return count


def _attaque_phrase(x: np.ndarray, sr: int, segments) -> float:
    """Énergie des 100 premières ms d'un segment / énergie à +200–300 ms.
    Proche de 1 ou plus = attaque abrupte (synthèse), ~0,3–0,8 = montée
    naturelle de la voix en début de phrase."""
    rms = _frame_rms(x, sr)
    ratios = []
    for a, b in segments:
        ia, ib = int(a * 100), int(b * 100)
        if ib - ia >= 30:
            denom = np.mean(rms[ia + 20:ia + 30])
            if denom > 0:
                ratios.append(float(np.mean(rms[ia:ia + 10]) / denom))
    return float(np.median(ratios)) if ratios else 0.0


def _largeur_formants(x: np.ndarray, sr: int) -> float:
    """Largeur de bande médiane des formants (LPC ordre 14, pôles
    200–4500 Hz). Des résonances très étroites sonnent métalliques."""
    y = np.append(x[0], x[1:] - 0.97 * x[:-1]) if len(x) > 1 else x
    frame, hop, order = int(sr * 0.03), int(sr * 0.02), 14
    bws = []
    for start in range(0, len(y) - frame, hop):
        seg = y[start:start + frame] * np.hanning(frame)
        if np.sqrt(np.mean(seg ** 2)) < 0.02:
            continue
        r = np.correlate(seg, seg, "full")[len(seg) - 1:len(seg) + order]
        if r[0] <= 0:
            continue
        a = np.zeros(order + 1); a[0] = 1.0; e = r[0]
        for i in range(1, order + 1):
            acc = r[i] + np.sum(a[1:i] * r[i - 1:0:-1])
            k = -acc / e
            a_new = a.copy(); a_new[1:i] += k * a[i - 1:0:-1]; a_new[i] = k
            a = a_new; e *= (1 - k * k)
            if e <= 0:
                break
        roots = np.roots(a)
        roots = roots[np.imag(roots) > 0.01]
        if not len(roots):
            continue
        freq = np.angle(roots) * sr / (2 * np.pi)
        keep = (freq > 200) & (freq < 4500)
        if keep.any():
            rad = np.clip(np.abs(roots[keep]), 0.01, 0.999)
            bws.append(float(np.median(-np.log(rad) * sr / np.pi)))
    return float(np.median(bws)) if bws else 0.0

# ------------------------------------------------------- F0 + spectre

def _frame_features(x: np.ndarray, sr: int) -> dict[str, np.ndarray]:
    """Trames de 40 ms, pas 10 ms.

    Deux collections : F0/énergie sur les trames voisées (autocorrélation
    forte), et statistiques spectrales sur toutes les trames franchement
    sonores (rms >= 0,033) — restreindre le spectre aux trames les plus
    périodiques biaiserait CPP/inclinaison vers le haut.
    """
    frame, hop = int(sr * 0.04), int(sr * 0.01)
    win = np.hanning(frame)
    freqs = np.fft.rfftfreq(frame, 1 / sr)
    lo, hi = int(sr / 400), int(sr / 60)
    cols: dict[str, list[float]] = {k: [] for k in
        ("t", "f0", "strength", "rms",
         "centroid", "tilt", "zcr", "flux", "cpp", "crest")}
    prev_mag = None
    for start in range(0, len(x) - frame, hop):
        seg = x[start:start + frame]
        rms = float(np.sqrt(np.mean(seg ** 2)))
        if rms < 0.022:
            prev_mag = None
            continue
        s = seg - seg.mean()
        corr = np.correlate(s, s, "full")[len(s) - 1:]
        if corr[0] > 0 and hi < len(corr):
            lag = lo + int(np.argmax(corr[lo:hi]))
            strength = float(corr[lag] / corr[0])
            if strength >= 0.3:
                cols["t"].append(start / sr)
                cols["f0"].append(sr / lag)
                cols["strength"].append(strength)
                cols["rms"].append(rms)
        if rms < 0.033:
            prev_mag = None
            continue
        spec = np.abs(np.fft.rfft(s * win)) ** 2 + 1e-12
        mag = np.sqrt(spec)
        mag_n = mag / mag.sum()
        flux = float(np.sqrt(np.sum((mag_n - prev_mag) ** 2))) if prev_mag is not None else np.nan
        prev_mag = mag_n
        cep = np.fft.irfft(np.log(spec))
        reg_q = np.arange(int(sr / 500), int(sr / 50))
        base = np.polyval(np.polyfit(reg_q, cep[reg_q], 1), np.arange(len(cep)))
        cols["centroid"].append(float((freqs * spec).sum() / spec.sum()))
        cols["tilt"].append(float(np.log10(
            spec[(freqs > 2000) & (freqs < 5000)].sum() / spec[freqs < 1000].sum())))
        cols["zcr"].append(float(np.mean(np.abs(np.diff(np.sign(seg)))) / 2))
        cols["flux"].append(flux)
        cols["cpp"].append(float(np.max(cep[lo:hi] - base[lo:hi])))
        band = (freqs > 500) & (freqs < 6000)
        cols["crest"].append(float(np.max(spec[band]) / np.mean(spec[band])))
    return {k: np.array(v) for k, v in cols.items()}


def analyze(x: np.ndarray, sr: int, texte: str) -> dict:
    """Toutes les métriques brutes pour un signal + texte attendu."""
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    xn = x / peak if peak > 0 else x
    duree = len(x) / sr if sr else 0.0
    seg = segment_speech(xn, sr)
    segments, pauses = seg["segments"], seg["pauses_longues"]
    phrases = sentences(texte)
    n_mots = sum(len(p) for p in phrases)
    parle = sum(b - a for a, b in segments)
    m: dict = {
        "duree_s": round(duree, 2),
        "duree_parlee_s": round(parle, 2),
        "crete": round(peak, 3),
        "mots_attendus": n_mots,
        "phrases_attendues": len(phrases),
        "segments": len(segments),
        "pauses_longues": len(pauses),
        # Frontières de phrase + pauses internes de ponctuation
        # (virgule/point-virgule/deux-points) : la parole humaine
        # marque aussi ces frontières (pauses internes 150-450 ms,
        # stats 2026-12-30) ; ne compter que les phrases pénalisait
        # une prosodie pourtant alignée sur la ponctuation.
        "pauses_attendues": max(0, len(phrases) - 1)
        + sum(texte.count(c) for c in ",;:—"),
        "pause_moyenne_s": round(float(np.mean(pauses)), 2) if pauses else 0.0,
        "pause_max_s": round(float(np.max(pauses)), 2) if pauses else 0.0,
        "ratio_silence": round(float(sum(pauses) / duree), 3) if duree else 0.0,
        "pause_cv": round(float(np.std(pauses) / np.mean(pauses)), 3) if len(pauses) >= 2 and np.mean(pauses) > 0 else 0.0,
        "micro_pauses": seg["micro_pauses"],
        "micro_pauses_par_phrase": round(seg["micro_pauses"] / max(len(phrases), 1), 2),
        "mots_par_min_parles": round(n_mots / parle * 60) if parle > 0 else 0,
        "mots_par_min_total": round(n_mots / duree * 60) if duree > 0 else 0,
    }
    # proportionnalité durées de segments / mots par phrase (si alignés)
    if len(segments) == len(phrases) and len(phrases) >= 3:
        durs = np.array([b - a for a, b in segments])
        mots = np.array([len(p) for p in phrases], dtype=float)
        if np.std(mots) > 0 and np.std(durs) > 0:
            m["corr_duree_phrase"] = round(float(np.corrcoef(durs, mots)[0, 1]), 3)

    f = _frame_features(xn, sr)
    if len(f["f0"]) < 20:
        m.update({"f0_mediane_hz": 0, "f0_iqr_demi_tons": 0.0,
                  "trames_voisees": int(len(f["f0"]))})
        return m
    med = float(np.median(f["f0"]))
    st = 12 * np.log2(f["f0"] / med)
    keep = np.abs(st) < 12
    t, st = f["t"][keep], st[keep]
    strength = np.clip(f["strength"][keep], 0.01, 0.999)
    hnr = 10 * np.log10(strength / (1 - strength))
    dt, dst = np.diff(t), np.diff(st)
    consec = dt < 0.025
    slopes, drops, starts, ends, ranges = [], [], [], [], []
    for a, b in segments:
        mask = (t >= a) & (t <= b)
        if mask.sum() < 8:
            continue
        tt, ss = t[mask], st[mask]
        if b - a > 0.4:
            slopes.append(float(np.polyfit(tt - tt[0], ss, 1)[0]))
        k = max(2, int(len(ss) * 0.2))
        starts.append(float(np.median(ss[:k])))
        ends.append(float(np.median(ss[-k:])))
        mid = ss[len(ss) // 3: 2 * len(ss) // 3 + 1]
        drops.append(float(np.median(mid) - np.median(ss[-k:])))
        ranges.append(float(np.percentile(ss, 90) - np.percentile(ss, 10)))
    resets = [starts[i + 1] - ends[i] for i in range(len(starts) - 1)]
    flux = f["flux"]
    m.update({
        "trames_voisees": int(len(st)),
        "f0_mediane_hz": round(med),
        "f0_iqr_demi_tons": round(float(np.percentile(st, 75) - np.percentile(st, 25)), 2),
        "f0_ecart_type_demi_tons": round(float(np.std(st)), 2),
        "f0_p90_p10_demi_tons": round(float(np.percentile(st, 90) - np.percentile(st, 10)), 2),
        "intensite_sd_db": round(float(np.std(20 * np.log10(np.maximum(f["rms"][keep], 1e-6)))), 2),
        "intensite_p90_p10_db": round(float(np.percentile(20 * np.log10(np.maximum(f["rms"][keep], 1e-6)), 90) - np.percentile(20 * np.log10(np.maximum(f["rms"][keep], 1e-6)), 10)), 2),
        "f0_saut_median_demi_tons": round(float(np.median(np.abs(dst[consec]))), 3) if consec.any() else 0.0,
        "contour_etendue_mediane_demi_tons": round(float(np.median(ranges)), 2) if ranges else 0.0,
        "chute_finale_mediane_demi_tons": round(float(np.median(drops)), 2) if drops else 0.0,
        "declinaison_mediane_demi_tons_s": round(float(np.median(slopes)), 2) if slopes else 0.0,
        "part_declins_negatifs": round(float(np.mean([s < 0 for s in slopes])), 2) if slopes else 0.0,
        "reset_mediane_demi_tons": round(float(np.median(resets)), 2) if resets else 0.0,
        "hnr_median_db": round(float(np.median(hnr)), 2),
        "cpp_median": round(float(np.median(f["cpp"]) if len(f["cpp"]) else 0.0), 3),
        "centroide_median_hz": round(float(np.median(f["centroid"]) if len(f["centroid"]) else 0.0)),
        "inclinaison_spectrale_mediane": round(float(np.median(f["tilt"]) if len(f["tilt"]) else 0.0), 2),
        "zcr_median": round(float(np.median(f["zcr"]) if len(f["zcr"]) else 0.0), 3),
        "flux_spectral_median": round(float(np.nanmedian(flux)), 4) if np.isfinite(flux).any() else 0.0,
        "energie_cv": round(float(np.std(f["rms"][keep]) / np.mean(f["rms"][keep])), 3),
        "crete_spectrale_mediane": round(float(np.median(f["crest"]) if len(f["crest"]) else 0.0), 1),
        "attaque_phrase_mediane": round(_attaque_phrase(xn, sr, segments), 2),
        "largeur_formants_mediane_hz": round(_largeur_formants(xn, sr)),
    })
    return m

"""Per-row checks that are cheap and catch the usual ASR fine-tuning data problems."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass

import numpy as np

from .audio import AudioInfo
from .manifest import Row, normalize_text, text_units

WHISPER_MAX_S = 30.0

SEVERITY = {
    "missing_audio": "error",
    "unreadable_audio": "error",
    "empty_text": "error",
    "duplicate_audio": "error",
    "duration_mismatch": "error",
    "speaker_leak": "error",
    "over_30s": "warning",
    "too_short": "warning",
    "rate_too_fast": "warning",
    "rate_too_slow": "warning",
    "clipping": "warning",
    "near_silent": "warning",
    "sample_rate_mix": "warning",
    "unnormalized_text": "info",
    "rare_characters": "info",
    "duplicate_text": "info",
}

_DIGIT = re.compile(r"\d")
_URL = re.compile(r"https?://|www\.|@\w")
_TAG = re.compile(r"[\[<{(][^\]>})]{1,24}[\]>})]")


@dataclass
class Issue:
    row: int
    code: str
    severity: str
    message: str

    def to_dict(self) -> dict:
        return asdict(self)


def _issue(row: int, code: str, message: str) -> Issue:
    return Issue(row=row, code=code, severity=SEVERITY[code], message=message)


def lint_rows(
    rows: list[Row],
    durations: list[float | None],
    offsets: list[int] | None = None,
    audio: dict[int, AudioInfo] | None = None,
    rate_z: float = 3.5,
    min_duration: float = 0.3,
    max_duration: float = WHISPER_MAX_S,
) -> list[Issue]:
    issues: list[Issue] = []
    n = len(rows)
    offsets = offsets or [0] * n
    audio = audio or {}

    # --- audio file level -------------------------------------------------------
    rates: Counter = Counter()
    for r in rows:
        info = audio.get(r.index)
        if info is None:
            continue
        if not info.ok:
            code = "missing_audio" if info.error == "missing" else "unreadable_audio"
            issues.append(_issue(r.index, code, f"{r.audio}: {info.error}"))
            continue
        if info.sample_rate:
            rates[info.sample_rate] += 1
        if r.duration is not None and info.duration is not None:
            gap = abs(r.duration - info.duration)
            if gap > max(0.1, 0.05 * info.duration):
                issues.append(_issue(r.index, "duration_mismatch",
                                     f"manifest says {r.duration:.2f}s, file is {info.duration:.2f}s"))
        if info.clipped_fraction is not None and info.clipped_fraction > 0.001:
            issues.append(_issue(r.index, "clipping", f"{info.clipped_fraction:.2%} of samples at full scale"))
        if info.rms_dbfs is not None and info.rms_dbfs < -50:
            issues.append(_issue(r.index, "near_silent", f"RMS {info.rms_dbfs} dBFS"))
    if len(rates) > 1:
        common = rates.most_common(1)[0][0]
        for r in rows:
            info = audio.get(r.index)
            if info and info.ok and info.sample_rate and info.sample_rate != common:
                issues.append(_issue(r.index, "sample_rate_mix",
                                     f"{info.sample_rate} Hz (most clips are {common} Hz)"))

    # --- duplicates -------------------------------------------------------------
    by_audio: dict[str, list[int]] = defaultdict(list)
    by_text: dict[str, list[int]] = defaultdict(list)
    for r in rows:
        if r.audio:
            by_audio[r.audio].append(r.index)
        t = normalize_text(r.text)
        if t:
            by_text[t].append(r.index)
    for path, idx in by_audio.items():
        if len(idx) > 1:
            for i in idx[1:]:
                issues.append(_issue(i, "duplicate_audio", f"{path} also used by row {idx[0]}"))
    for idx in by_text.values():
        if len(idx) > 1:
            for i in idx[1:]:
                issues.append(_issue(i, "duplicate_text", f"same transcript as row {idx[0]}"))

    # --- text -------------------------------------------------------------------
    char_counts: Counter = Counter()
    for r in rows:
        char_counts.update(ch for ch in unicodedata.normalize("NFKC", r.text) if not ch.isspace())
    total = sum(char_counts.values()) or 1
    rare = {ch for ch, c in char_counts.items() if c <= 2 and c / total < 1e-4}
    for r in rows:
        if not normalize_text(r.text):
            issues.append(_issue(r.index, "empty_text", "transcript is empty after normalization"))
            continue
        flags = []
        if _DIGIT.search(r.text):
            flags.append("digits")
        if _URL.search(r.text):
            flags.append("url/handle")
        if _TAG.search(r.text):
            flags.append("bracketed tag")
        if flags:
            issues.append(_issue(r.index, "unnormalized_text", ", ".join(flags)))
        odd = sorted({ch for ch in r.text if ch in rare})
        if odd:
            shown = " ".join(f"{ch!r}(U+{ord(ch):04X})" for ch in odd[:5])
            issues.append(_issue(r.index, "rare_characters", shown))

    # --- duration and speaking rate --------------------------------------------
    rate = np.full(n, np.nan)
    for i, (r, d) in enumerate(zip(rows, durations)):
        if d is None:
            continue
        if d > max_duration:
            issues.append(_issue(r.index, "over_30s", f"{d:.1f}s exceeds the {max_duration:.0f}s Whisper window"))
        if d < min_duration:
            issues.append(_issue(r.index, "too_short", f"{d:.2f}s"))
        u = text_units(r.text)
        if u > 0 and d > 0 and offsets[i] == 0:
            rate[i] = np.log(u / d)
    m = np.isfinite(rate)
    if m.sum() >= 20:
        med = np.median(rate[m])
        mad = 1.4826 * np.median(np.abs(rate[m] - med)) or 1e-6
        for i in np.where(m)[0]:
            z = (rate[i] - med) / mad
            cps = float(np.exp(rate[i]))
            if z > rate_z:
                msg = f"{cps:.1f} chars/s vs median {np.exp(med):.1f}: transcript longer than the audio"
                issues.append(_issue(rows[i].index, "rate_too_fast", msg))
            elif z < -rate_z:
                msg = f"{cps:.1f} chars/s vs median {np.exp(med):.1f}: untranscribed speech or long silence"
                issues.append(_issue(rows[i].index, "rate_too_slow", msg))

    # --- speaker leakage across splits -----------------------------------------
    spk_splits: dict[str, set] = defaultdict(set)
    for r in rows:
        if r.speaker and r.split:
            spk_splits[r.speaker].add(r.split)
    leaked = {s for s, sp in spk_splits.items() if len(sp) > 1}
    if leaked:
        for r in rows:
            if r.speaker in leaked:
                issues.append(_issue(r.index, "speaker_leak",
                                     f"speaker {r.speaker} appears in splits {sorted(spk_splits[r.speaker])}"))
    return issues

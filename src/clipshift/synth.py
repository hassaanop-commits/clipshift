"""Synthetic speech manifests with known, injected misalignments (for demos and benchmarks).

Durations are generated from transcript length the way real read speech behaves:
a per-speaker base rate, per-clip rate jitter (log-normal), plus leading/trailing
silence. Hypotheses imitate an ASR system at a chosen character error rate.
"""

from __future__ import annotations

import random

SYLLABLES = (
    "ka ri lo ma ne su ta pe di bo ra mi no lu se ha ja ve zu qi "
    "an el or is um ten sar mor lin ber dal kun fas"
).split()


def _word(rng: random.Random) -> str:
    return "".join(rng.choice(SYLLABLES) for _ in range(rng.choice((1, 2, 2, 3, 3, 4))))


def _sentence(rng: random.Random, words: int) -> str:
    return " ".join(_word(rng) for _ in range(words)).capitalize() + rng.choice((".", ".", "?", "!"))


def _corrupt(rng: random.Random, text: str, cer: float) -> str:
    out = []
    letters = "abcdefghijklmnopqrstuvwxyz"
    for ch in text.lower():
        r = rng.random()
        if r < cer / 3:
            continue  # deletion
        if r < 2 * cer / 3:
            out.append(rng.choice(letters))  # substitution
        elif r < cer:
            out.append(ch + rng.choice(letters))  # insertion
        else:
            out.append(ch)
    return "".join(c for c in "".join(out) if c.isalnum() or c == " ")


def make_dataset(
    n: int = 1000,
    speakers: int = 40,
    rate_jitter: float = 0.18,
    cer: float = 0.15,
    seed: int = 0,
) -> list[dict]:
    """Correctly aligned utterances: audio, text, duration, pred_text, speaker."""
    rng = random.Random(seed)
    base = {f"spk{s:03d}": rng.lognormvariate(2.6, 0.12) for s in range(speakers)}  # ~13.5 chars/s
    rows = []
    for i in range(n):
        spk = rng.choice(list(base))
        words = max(2, int(rng.lognormvariate(2.2, 0.55)))
        text = _sentence(rng, words)
        chars = sum(1 for c in text if c.isalnum())
        rate = base[spk] * rng.lognormvariate(0.0, rate_jitter)
        dur = chars / rate + rng.uniform(0.25, 1.1)
        rows.append(
            {
                "audio_filepath": f"clips/{spk}/utt_{i:06d}.wav",
                "text": text,
                "duration": round(dur, 3),
                "pred_text": _corrupt(rng, text, cer),
                "speaker": spk,
            }
        )
    return rows


def inject_shift(rows: list[dict], start: int, end: int, offset: int) -> list[int]:
    """Make rows[start:end] carry the transcript of row i + offset (in place).

    Returns the ground-truth offset per row. Audio-derived fields (duration, pred_text)
    stay with the audio; only ``text`` moves, which is what a broken join or a dropped
    row in a CSV export does.
    """
    texts = [r["text"] for r in rows]
    truth = [0] * len(rows)
    for i in range(start, min(end, len(rows))):
        j = i + offset
        if 0 <= j < len(rows):
            rows[i]["text"] = texts[j]
            truth[i] = offset
    return truth


def demo_manifest(n: int = 1200, seed: int = 7) -> tuple[list[dict], list[int]]:
    """A manifest with two realistic breaks: one dropped row, then a second one later."""
    rows = make_dataset(n=n, seed=seed)
    truth = [0] * n
    a, b = int(n * 0.35), int(n * 0.70)
    t1 = inject_shift(rows, a, b, 1)
    t2 = inject_shift(rows, b, n - 2, 2)
    for i in range(n):
        truth[i] = t1[i] or t2[i]
    return rows, truth

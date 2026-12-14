"""Detection power vs. speaking-rate noise, shifted-block length and evidence source.

Synthetic manifests (clipshift.synth) with one shifted block of known position and lead.
A block counts as detected when a medium/high-confidence segment with the right lead
covers at least half of it. False alarms are measured on clean manifests (same seeds).

    python benchmarks/run_benchmark.py > benchmarks/results.md
"""

from __future__ import annotations

import random

from clipshift.align import detect_offsets
from clipshift.synth import inject_shift, make_dataset

N, SEEDS = 1000, 20
JITTERS = (0.12, 0.18, 0.25, 0.35)
BLOCKS = (10, 25, 50, 100, 300)


def run(jitter, block, evidence, cer=0.15):
    hits = fp_rows = clean_fp = 0
    for seed in range(SEEDS):
        rng = random.Random(seed)
        rows = make_dataset(n=N, seed=seed, rate_jitter=jitter, cer=cer)
        clean = [dict(r) for r in rows]
        lead = rng.choice((-2, -1, 1, 2))
        start = rng.randrange(50, N - block - 50)
        truth = inject_shift(rows, start, start + block, lead)
        for data, is_clean in ((rows, False), (clean, True)):
            durs = [r["duration"] for r in data] if "duration" in evidence else [None] * N
            hyps = [r["pred_text"] for r in data] if "hyp" in evidence else None
            res = detect_offsets(durs, [r["text"] for r in data], hyps)
            segs = [s for s in res.shifted_segments if s.confidence in ("high", "medium")]
            if is_clean:
                clean_fp += bool(segs)
                continue
            covered = sum(
                1 for s in segs if s.offset == lead
                for i in range(s.start, s.end + 1) if truth[i] == lead
            )
            hits += covered >= block / 2
            fp_rows += sum(1 for s in segs for i in range(s.start, s.end + 1) if truth[i] != s.offset)
    return hits / SEEDS, fp_rows / SEEDS, clean_fp / SEEDS


def main():
    print(f"Synthetic manifests: {N} rows, {SEEDS} seeds per cell, one shifted block (lead ±1/±2).\n")
    for evidence in ("duration", "duration+hyp"):
        print(f"### Evidence: {evidence}" + (" (simulated ASR at 15% CER)" if "hyp" in evidence else ""))
        print()
        print("| rate jitter (log SD) | " + " | ".join(f"block {b}" for b in BLOCKS) + " | false alarms on clean |")
        print("|---|" + "---:|" * (len(BLOCKS) + 1))
        for j in JITTERS:
            cells, fa = [], 0.0
            for b in BLOCKS:
                det, _, clean_fp = run(j, b, evidence)
                cells.append(f"{det:.0%}")
                fa = max(fa, clean_fp)
            print(f"| {j} | " + " | ".join(cells) + f" | {fa:.0%} |")
        print()


if __name__ == "__main__":
    main()

# clipshift

**Find speech-dataset rows where the audio carries another clip's transcript — without the original transcripts, and without running a model.**

[![ci](https://github.com/hassaanop-commits/clipshift/actions/workflows/ci.yml/badge.svg)](https://github.com/hassaanop-commits/clipshift/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.10%2B-blue) ![deps](https://img.shields.io/badge/deps-numpy-lightgrey) ![license](https://img.shields.io/badge/license-MIT-green)

A row that drops out of a CSV export, a join on the wrong key or an off-by-one in a
re-upload script silently pairs every following clip with its neighbour's text.
Nothing crashes. The model trains, WER looks a bit worse, and nobody looks at the
data again.

This happens with real public data. A November 2026 audit of the Hugging Face mirror
`arbml/sudanese_dialect_speech` found that only **85 of its 3,547 rows** carry the
transcript of their own audio file. 1,554 rows carry the next clip's transcript and
1,907 carry the one after that
([Hamed, *What Is in a WER?*, arXiv:2611.35185](https://arxiv.org/abs/2611.35185)).
That audit could only catch the problem by comparing every row against the
original Zenodo archive. Most datasets have no such reference.

`clipshift` detects the shift from the manifest alone:

* **Duration evidence (always available).** Transcript length follows clip duration,
  because people speak at a fairly steady rate. When the text column slides by *k*
  rows, that relationship breaks for exactly the affected rows.
* **Hypothesis evidence (optional).** If the manifest has ASR output (`pred_text` from
  Whisper, NeMo or anything else), each row is also compared against the transcripts of
  its neighbours. Even a bad ASR system (15–30% CER) is far closer to the right
  transcript than to the wrong one.

A Viterbi decoder over offsets `-K..K` turns this into contiguous segments
("rows 210–420 carry the transcript of clip *i*+1"). `clipshift repair` writes a
re-paired manifest, and `scan` returns exit code 2 when a shift is found, so CI catches
it before training starts.

It also runs the checks every ASR fine-tuning run needs: missing or corrupt audio,
manifest vs real duration, clips over Whisper's 30 s window, speaking-rate outliers,
clipping, near-silent files, mixed sample rates, duplicates, unnormalized text (digits,
URLs, `[noise]` tags), rare characters and speaker leakage across splits.

## Install

```bash
pip install git+https://github.com/hassaanop-commits/clipshift
# FLAC/OGG/MP3 probing (WAV works with the standard library):
pip install "clipshift[audio] @ git+https://github.com/hassaanop-commits/clipshift"
```

## Quick start

```bash
clipshift demo                      # synthetic manifest with two injected breaks
clipshift scan train_manifest.json  # NeMo JSONL; also .tsv (Common Voice), .csv, .json
```

```
MISALIGNED: 389 of 600 rows (64.8%) carry another clip's transcript (text lead +1, +2).

rows 600  hours 0.844  evidence duration+hypothesis
duration~length correlation by text lead: -3:-0.008  -2:+0.012  -1:-0.013  +0:+0.363  +1:+0.333  +2:+0.273  +3:-0.009
  rows      0-209    lead ok  evidence      0.0  -
  rows    210-420    lead +1  evidence   1244.0  high
  rows    421-421    lead -2  evidence      0.2  boundary
  rows    422-599    lead +2  evidence   1041.0  high
```

The full Markdown report is in [`examples/report.md`](examples/report.md).

Look at the correlation row first. Over the whole manifest, lead +1 explains
transcript length about as well as lead 0 does, which a correctly paired dataset never
shows. Inside each segment the contrast is sharp: Spearman 0.90 under the detected lead
against 0.05 as written.

### Common options

```bash
# open the audio: real durations, missing/corrupt files, clipping, silence, sample rates
clipshift scan manifest.jsonl --audio-root /data/speech --probe-audio --md report.md --json report.json

# Common Voice style TSV, with Whisper output in a column called whisper_text
clipshift scan validated.tsv --pred-col whisper_text

# a mirror that reordered rows but kept file names: check in file-name order
clipshift scan mirror.csv --sort natural

# write a re-paired manifest (only high-confidence segments are changed)
clipshift repair manifest.jsonl --out manifest.fixed.jsonl
```

| exit code | meaning |
|---:|---|
| 0 | no shift (and, with `--fail-on error`, no error-level checks) |
| 1 | error-level checks failed (`--fail-on error`) |
| 2 | audio/transcript shift detected |
| 3 | could not read the manifest |

### Python API

```python
from clipshift import load_manifest, scan, repair

result = scan(load_manifest("train_manifest.json"))
for seg in result.alignment.shifted_segments:
    print(seg.start, seg.end, seg.offset, seg.confidence)
fixed_rows, stats = repair(result)
```

## How it works

For correctly paired rows, `log(chars) ≈ a + b·log(seconds)` with a robust residual SD of
about 0.2–0.3 (per-clip speaking-rate variation). For every row *i* and candidate
offset *k*, the emission cost is the truncated squared residual of the transcript in row
*i+k* against the duration of clip *i*. With ASR hypotheses, `w·(1 − Dice)` on
character bigrams is added. Character bigrams are script-agnostic and cost O(length),
so Arabic, Urdu, Devanagari and CJK work the same way. Changing the offset between rows
costs a fixed penalty, so the Viterbi path comes out as a few segments, not noise. The
rate line is refit on the decoded pairing and decoding repeats, so a manifest shifted
from its first row onward is also recovered.

Each segment reports:

* **evidence**: total cost under the manifest's own pairing minus the cost under the
  detected lead. It works like a log-likelihood ratio: ≥15 over ≥8 rows is `high`, ≥6 is `medium`.
* **corr (this lead) / corr (as written)**: Spearman correlation of duration and transcript length inside the segment.
* **boundary**: 1–2 rows at a break, usually the clip whose own transcript was the dropped row.

## Benchmark

Synthetic manifests of 1,000 rows. Each has one shifted block (lead ±1 or ±2) at a random
position. Speaking-rate jitter runs from studio-read speech (0.12) to spontaneous speech
(0.35), with 20 seeds per cell. A block counts as detected when a medium/high segment with the
right lead covers at least half of it. False alarms are measured on the same manifests
before the shift was injected. Reproduce with `python benchmarks/run_benchmark.py`.

**Duration only**

| rate jitter (log SD) | block 10 | block 25 | block 50 | block 100 | block 300 | false alarms on clean |
|---|---:|---:|---:|---:|---:|---:|
| 0.12 | 95% | 100% | 100% | 100% | 100% | 0% |
| 0.18 | 85% | 100% | 100% | 100% | 100% | 0% |
| 0.25 | 50% | 100% | 100% | 100% | 100% | 0% |
| 0.35 | 35% | 100% | 100% | 100% | 100% | 0% |

**Duration + ASR hypotheses at 15% CER**: 100% in every cell, with 0% false alarms.

Duration alone finds any shift of 25+ rows. That covers the usual case, where one
dropped row shifts everything after it. Short swaps of about 10 rows need hypotheses.

## Limits

* The duration signal needs clip lengths to vary. If every clip was cut to the same
  length (fixed 10 s windows), use hypotheses: run any cheap ASR model and put its
  output in `pred_text`.
* It finds *systematic* misalignment: runs of rows paired with neighbours. A single row
  with the wrong transcript shows up only as a speaking-rate outlier (`rate_too_fast` /
  `rate_too_slow`), and with hypotheses the evidence for that row is visible in the JSON report.
* Offsets are searched within `±--max-offset` (default 3). Raise it for
  bigger slips. Cost grows linearly with it.
* The benchmark is simulated. Real-world power depends on your data's duration spread
  and speaking-rate variance. The offset-profile row in the report shows both.

## License

MIT

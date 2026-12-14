# clipshift report — `shifted_manifest.jsonl`

**MISALIGNED: 389 of 600 rows (64.8%) carry another clip's transcript (text lead +1, +2).**

| rows | hours | alignment evidence | shifted rows | errors | warnings | info |
|---:|---:|---|---:|---:|---:|---:|
| 600 | 0.844 | duration+hypothesis | 389 | 0 | 0 | 2 |

## Alignment

How well clip duration predicts transcript length if the whole text column were shifted by *k* rows (Spearman). A correctly paired manifest peaks at 0.

| text lead k | -3 | -2 | -1 | +0 | +1 | +2 | +3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| correlation | -0.008 | +0.012 | -0.013 | +0.363 | +0.333 | +0.273 | -0.009 |

| rows | text lead | meaning | evidence | corr (this lead) | corr (as written) | confidence |
|---|---:|---|---:|---:|---:|---|
| 0–209 (210) | +0 | paired correctly | 0.0 | +0.938 | +0.938 | - |
| 210–420 (211) | +1 | row i holds the transcript of clip i+1 | 1244.0 | +0.903 | +0.049 | high |
| 421–421 (1) | -2 | row at a break; its own transcript is probably missing from the manifest | 0.2 | — | — | boundary |
| 422–599 (178) | +2 | row i holds the transcript of clip i+2 | 1041.0 | +0.917 | -0.055 | high |

Rate model: log(chars) = 2.297 + 1.050·log(seconds), robust SD 0.232. Evidence = cost under the manifest's pairing minus cost under the detected lead, summed over the segment.

## Checks

| check | severity | rows | examples |
|---|---|---:|---|
| `duplicate_text` | info | 2 | row 598: same transcript as row 596; row 599: same transcript as row 597 |

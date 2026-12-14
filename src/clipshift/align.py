"""Detect off-by-N pairing between audio clips and transcripts.

Model
-----
For a correctly paired clip, the log of the transcript's spoken length is close to a
linear function of the log duration (speakers talk at a roughly stable rate). If a
manifest lost or gained a row, audio ``i`` carries the transcript of clip ``i + k``
for a whole run of rows. We decode the hidden offset ``k`` for every row with a
Viterbi pass over states ``-K..K``:

* emission cost (duration evidence) = truncated squared residual of
  ``log len(text[i+k])`` against the fitted rate line at ``log dur[i]``;
* emission cost (hypothesis evidence, optional) = ``w * (1 - dice(pred[i], text[i+k]))``
  on character bigrams, when ASR hypotheses are available in the manifest;
* a switch penalty for changing the offset between consecutive rows, so offsets
  come out as contiguous segments (one dropped row shifts everything after it).

The rate line is refit on the decoded pairing for a few rounds, which makes the
method work even when the *whole* manifest is shifted.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field

import numpy as np

from .manifest import normalize_text, text_units

CAP = 3.0  # residuals beyond CAP robust SDs cost the same (heavy-tailed speech rates)


@dataclass
class Segment:
    start: int  # first row (inclusive), manifest order
    end: int  # last row (inclusive)
    offset: int  # text lead: rows here carry the transcript of clip i + offset
    #             (so the correct transcript for audio row i sits in row i - offset)
    rows: int
    evidence: float  # cost(offset 0) - cost(offset) over the segment; higher = stronger
    corr_here: float | None  # Spearman(duration, text length) under this offset
    corr_zero: float | None  # same, under the manifest's own pairing
    confidence: str  # high / medium / low / boundary ("-" for unshifted segments)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class AlignmentResult:
    offsets: list[int]  # per audio row: text lead (0 = paired correctly)
    segments: list[Segment]
    mode: str  # "duration", "hypothesis" or "duration+hypothesis"
    rate_intercept: float
    rate_slope: float
    rate_scale: float
    offset_profile: dict[int, float | None] = field(default_factory=dict)
    usable_rows: int = 0

    @property
    def shifted_segments(self) -> list[Segment]:
        return [s for s in self.segments if s.offset != 0]

    @property
    def shifted_rows(self) -> int:
        return sum(s.rows for s in self.shifted_segments if s.confidence in ("high", "medium"))

    def to_dict(self) -> dict:
        return {
            "mode": self.mode,
            "usable_rows": self.usable_rows,
            "rate_model": {
                "intercept": round(self.rate_intercept, 4),
                "slope": round(self.rate_slope, 4),
                "robust_sd": round(self.rate_scale, 4),
            },
            "offset_profile": {str(k): v for k, v in self.offset_profile.items()},
            "segments": [s.to_dict() for s in self.segments],
            "shifted_rows": self.shifted_rows,
        }


def _rank(a: np.ndarray) -> np.ndarray:
    order = np.argsort(a, kind="mergesort")
    r = np.empty(len(a), dtype=float)
    r[order] = np.arange(len(a), dtype=float)
    # average ties
    vals, inv, counts = np.unique(a, return_inverse=True, return_counts=True)
    if len(vals) < len(a):
        sums = np.bincount(inv, weights=r)
        r = (sums / counts)[inv]
    return r


def spearman(x: np.ndarray, y: np.ndarray) -> float | None:
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 5:
        return None
    rx, ry = _rank(x[m]), _rank(y[m])
    if rx.std() == 0 or ry.std() == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def _bigrams(s: str) -> Counter:
    s = f" {s} "
    return Counter(s[i : i + 2] for i in range(len(s) - 1))


def dice(a: Counter, b: Counter) -> float:
    if not a or not b:
        return 0.0
    inter = sum((a & b).values())
    return 2.0 * inter / (sum(a.values()) + sum(b.values()))


def _shifted(arr: np.ndarray, k: int) -> np.ndarray:
    """out[i] = arr[i + k], NaN where out of range."""
    out = np.full(len(arr), np.nan)
    n = len(arr)
    if k >= 0:
        out[: n - k] = arr[k:]
    else:
        out[-k:] = arr[: n + k]
    return out


def _viterbi(cost: np.ndarray, switch: float) -> np.ndarray:
    n, S = cost.shape
    back = np.zeros((n, S), dtype=np.int32)
    acc = cost[0].copy()
    trans = switch * (1 - np.eye(S))
    for i in range(1, n):
        cand = acc[:, None] + trans  # from -> to
        back[i] = np.argmin(cand, axis=0)
        acc = cand[back[i], np.arange(S)] + cost[i]
    path = np.empty(n, dtype=np.int32)
    path[-1] = int(np.argmin(acc))
    for i in range(n - 1, 0, -1):
        path[i - 1] = back[i, path[i]]
    return path


def detect_offsets(
    durations: list[float | None],
    texts: list[str],
    hypotheses: list[str | None] | None = None,
    max_offset: int = 3,
    switch_penalty: float | None = None,
    use_duration: bool = True,
    hyp_weight: float = 8.0,
    iterations: int = 4,
) -> AlignmentResult:
    """Decode the per-row transcript offset. See module docstring for the model."""
    n = len(texts)
    K = max_offset
    S = 2 * K + 1
    ks = list(range(-K, K + 1))

    dur = np.array([d if (d is not None and d > 0) else np.nan for d in durations], dtype=float)
    units = np.array([text_units(t) for t in texts], dtype=float)
    x = np.log(np.clip(dur, 0.2, None))
    y = np.where(units > 0, np.log(np.maximum(units, 1)), np.nan)

    have_dur = use_duration and np.isfinite(x).sum() >= 10
    have_hyp = hypotheses is not None and sum(1 for h in hypotheses if h) >= 5
    if not have_dur and not have_hyp:
        raise ValueError(
            "not enough evidence: need durations for >=10 rows (manifest column or --probe-audio) "
            "or ASR hypotheses (pred_text) for >=5 rows"
        )
    mode = "+".join(m for m, on in (("duration", have_dur), ("hypothesis", have_hyp)) if on)
    if switch_penalty is None:
        switch_penalty = 6.0 if not have_hyp else 4.0

    ys = {k: _shifted(y, k) for k in ks}

    # profile: how well does duration explain transcript length under each global offset?
    # keyed by text lead (-k) to match the reported offsets
    profile = {-k: (round(c, 4) if (c := spearman(x, ys[k])) is not None else None) for k in ks}

    hyp_cost = None
    if have_hyp:
        tb = [_bigrams(normalize_text(t)) for t in texts]
        hb = [_bigrams(normalize_text(h)) if h else None for h in hypotheses]  # type: ignore[union-attr]
        hyp_cost = np.zeros((n, S))
        for s, k in enumerate(ks):
            for i in range(n):
                j = i + k
                if hb[i] is None:
                    continue  # no hypothesis for this row: neutral
                if j < 0 or j >= n:
                    hyp_cost[i, s] = hyp_weight
                else:
                    hyp_cost[i, s] = hyp_weight * (1.0 - dice(hb[i], tb[j]))

    # initial rate line from the best global offset (robust to a fully shifted manifest)
    if have_dur:
        valid_profile = {-lead: v for lead, v in profile.items() if v is not None}
        k0 = max(valid_profile, key=lambda k: valid_profile[k]) if valid_profile else 0
        path_k = np.full(n, k0)
    else:
        path_k = np.zeros(n, dtype=int)

    a = b = 0.0
    scale = 1.0
    cost = np.zeros((n, S))
    for _ in range(max(1, iterations)):
        cost[:] = 0.0
        if have_dur:
            yy = np.array([ys[int(k)][i] for i, k in enumerate(path_k)])
            m = np.isfinite(x) & np.isfinite(yy)
            if m.sum() >= 10:
                b, a = np.polyfit(x[m], yy[m], 1)
                res = yy[m] - (a + b * x[m])
                med = np.median(res)
                scale = max(1.4826 * np.median(np.abs(res - med)), 0.05)
                keep = np.abs(res - med) < 2.5 * scale  # trim and refit
                if keep.sum() >= 10:
                    b, a = np.polyfit(x[m][keep], yy[m][keep], 1)
                    res = yy[m] - (a + b * x[m])
                    scale = max(1.4826 * np.median(np.abs(res - np.median(res))), 0.05)
            pred = a + b * x
            for s, k in enumerate(ks):
                r = (ys[k] - pred) / scale
                c = 0.5 * np.minimum(r * r, CAP * CAP)
                oob = ~np.isfinite(ys[k])
                c[oob] = 0.5 * CAP * CAP + 1.0
                c[~np.isfinite(x)] = 0.0  # no duration: neutral
                cost[:, s] += c
        if hyp_cost is not None:
            cost += hyp_cost
        cost[:, [s for s, k in enumerate(ks) if k != 0]] += 0.25  # mild prior for the manifest as written
        new_path = np.array(ks)[_viterbi(cost, switch_penalty)]
        if np.array_equal(new_path, path_k):
            break
        path_k = new_path

    # internal state k: audio i's own transcript is found in row i + k.
    # Reported "text lead" is -k: the text column runs k rows ahead of the audio.
    offsets = [-int(k) for k in path_k]
    zero = ks.index(0)
    segments: list[Segment] = []
    start = 0
    for i in range(1, n + 1):
        if i == n or offsets[i] != offsets[start]:
            k = -offsets[start]
            s = ks.index(k)
            ev = float(cost[start:i, zero].sum() - cost[start:i, s].sum())
            sl = slice(start, i)
            ch = spearman(x[sl], ys[k][sl]) if have_dur else None
            cz = spearman(x[sl], ys[0][sl]) if have_dur else None
            rows = i - start
            if k == 0:
                conf = "-"
            elif ev >= 15 and rows >= 8:
                conf = "high"
            elif ev >= 6:
                conf = "medium"
            elif rows <= 2:
                conf = "boundary"  # short run at a break: its own transcript is usually not in the manifest
            else:
                conf = "low"
            segments.append(
                Segment(
                    start=start,
                    end=i - 1,
                    offset=-k,
                    rows=rows,
                    evidence=round(ev, 2),
                    corr_here=None if ch is None else round(ch, 3),
                    corr_zero=None if cz is None else round(cz, 3),
                    confidence=conf,
                )
            )
            start = i
    return AlignmentResult(
        offsets=offsets,
        segments=segments,
        mode=mode,
        rate_intercept=float(a),
        rate_slope=float(b),
        rate_scale=float(scale),
        offset_profile=profile,
        usable_rows=int(np.isfinite(x).sum()) if have_dur else sum(1 for h in hypotheses or [] if h),
    )

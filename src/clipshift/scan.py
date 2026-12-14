"""Orchestration: load -> (probe audio) -> detect offsets -> lint -> report / repair."""

from __future__ import annotations

import json
import os
from collections import Counter
from dataclasses import dataclass

from .align import AlignmentResult, detect_offsets
from .audio import AudioInfo, probe
from .lint import Issue, lint_rows
from .manifest import Row, natural_key


@dataclass
class ScanResult:
    rows: list[Row]
    order: list[int]  # manifest indices in the order used for alignment
    durations: list[float | None]  # aligned with `order`
    alignment: AlignmentResult | None
    alignment_error: str | None
    issues: list[Issue]
    audio: dict[int, AudioInfo]

    @property
    def offset_by_row(self) -> dict[int, int]:
        if not self.alignment:
            return {}
        return {self.order[p]: k for p, k in enumerate(self.alignment.offsets)}

    def summary(self) -> dict:
        sev = Counter(i.severity for i in self.issues)
        codes = Counter(i.code for i in self.issues)
        hours = sum(d for d in self.durations if d) / 3600
        shifted = self.alignment.shifted_rows if self.alignment else 0
        return {
            "rows": len(self.rows),
            "hours": round(hours, 3),
            "alignment_mode": self.alignment.mode if self.alignment else None,
            "shifted_rows": shifted,
            "shifted_share": round(shifted / max(len(self.rows), 1), 4),
            "issues_by_severity": dict(sev),
            "issues_by_code": dict(codes.most_common()),
        }

    def to_dict(self) -> dict:
        return {
            "summary": self.summary(),
            "alignment": self.alignment.to_dict() if self.alignment else {"error": self.alignment_error},
            "order": "manifest" if self.order == sorted(self.order) else "natural filename",
            "issues": [i.to_dict() for i in self.issues],
        }


def scan(
    rows: list[Row],
    sort: str = "manifest",
    audio_root: str | None = None,
    probe_audio: bool = False,
    max_offset: int = 3,
    switch_penalty: float | None = None,
    use_hypotheses: bool = True,
) -> ScanResult:
    order = list(range(len(rows)))
    if sort == "natural":
        order.sort(key=lambda i: natural_key(rows[i].audio))

    audio: dict[int, AudioInfo] = {}
    if probe_audio:
        for r in rows:
            path = r.audio if (audio_root is None or os.path.isabs(r.audio)) else os.path.join(audio_root, r.audio)
            audio[r.index] = probe(path)

    def dur(r: Row) -> float | None:
        if r.duration is not None:
            return r.duration
        info = audio.get(r.index)
        return info.duration if info and info.ok else None

    durations = [dur(rows[i]) for i in order]
    texts = [rows[i].text for i in order]
    hyps = [rows[i].pred_text for i in order] if use_hypotheses else None
    if hyps is not None and not any(hyps):
        hyps = None

    alignment, err = None, None
    try:
        alignment = detect_offsets(durations, texts, hyps, max_offset=max_offset, switch_penalty=switch_penalty)
    except ValueError as exc:
        err = str(exc)

    ordered_rows = [rows[i] for i in order]
    issues = lint_rows(ordered_rows, durations, alignment.offsets if alignment else None, audio)
    issues.sort(key=lambda i: (("error", "warning", "info").index(i.severity), i.row))
    return ScanResult(rows=rows, order=order, durations=durations, alignment=alignment,
                      alignment_error=err, issues=issues, audio=audio)


def repair(result: ScanResult, min_confidence: str = "high", keep_unresolved: bool = False) -> tuple[list[dict], dict]:
    """Re-pair audio with the transcript the alignment points to.

    Only segments at or above ``min_confidence`` are changed. Rows whose correct
    transcript is not in the manifest (the boundary rows of a dropped line) are
    dropped unless ``keep_unresolved``; they are then kept with ``clipshift_status``.
    """
    if result.alignment is None:
        raise ValueError(result.alignment_error or "no alignment")
    rank = {"boundary": -1, "low": 0, "medium": 1, "high": 2}
    floor = rank[min_confidence]
    rows, order = result.rows, result.order
    texts = [rows[i].text for i in order]
    fixed, stats = [], Counter()
    for seg in result.alignment.segments:
        apply = seg.offset != 0 and rank.get(seg.confidence, 0) >= floor
        for p in range(seg.start, seg.end + 1):
            r = rows[order[p]]
            rec = dict(r.raw)
            text_key = r.text_key
            if not apply:
                fixed.append(rec)
                stats["unchanged"] += 1
                continue
            src = p - seg.offset
            if 0 <= src < len(texts):
                rec[text_key] = texts[src]
                rec["clipshift_status"] = f"repaired (text lead {seg.offset:+d})"
                fixed.append(rec)
                stats["repaired"] += 1
            else:
                stats["unresolved"] += 1
                if keep_unresolved:
                    rec["clipshift_status"] = "unresolved: transcript not in manifest"
                    fixed.append(rec)
    return fixed, dict(stats)


def write_jsonl(records: list[dict], path: str) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

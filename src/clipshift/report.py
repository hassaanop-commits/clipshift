"""Markdown and terminal rendering of a :class:`~clipshift.scan.ScanResult`."""

from __future__ import annotations

from collections import defaultdict

from .scan import ScanResult


def _fmt(v) -> str:
    return "—" if v is None else (f"{v:+.3f}" if isinstance(v, float) else str(v))


def verdict(result: ScanResult) -> str:
    a = result.alignment
    if a is None:
        return f"Alignment not checked: {result.alignment_error}"
    strong = [s for s in a.shifted_segments if s.confidence in ("high", "medium")]
    if not strong:
        return "No audio/transcript shift detected."
    rows = sum(s.rows for s in strong)
    leads = sorted({s.offset for s in strong})
    return (
        f"MISALIGNED: {rows} of {len(result.rows)} rows ({rows / max(len(result.rows), 1):.1%}) "
        f"carry another clip's transcript (text lead {', '.join(f'{k:+d}' for k in leads)})."
    )


def to_markdown(result: ScanResult, source: str = "manifest", examples: int = 5) -> str:
    s = result.summary()
    a = result.alignment
    out = [f"# clipshift report — `{source}`", "", f"**{verdict(result)}**", ""]
    out += [
        "| rows | hours | alignment evidence | shifted rows | errors | warnings | info |",
        "|---:|---:|---|---:|---:|---:|---:|",
        f"| {s['rows']} | {s['hours']} | {s['alignment_mode'] or '—'} | {s['shifted_rows']} "
        f"| {s['issues_by_severity'].get('error', 0)} | {s['issues_by_severity'].get('warning', 0)} "
        f"| {s['issues_by_severity'].get('info', 0)} |",
        "",
    ]
    if a is not None:
        out += ["## Alignment", ""]
        if any(v is not None for v in a.offset_profile.values()):
            out += [
                "How well clip duration predicts transcript length if the whole text column were "
                "shifted by *k* rows (Spearman). A correctly paired manifest peaks at 0.",
                "",
                "| text lead k | " + " | ".join(f"{k:+d}" for k in sorted(a.offset_profile)) + " |",
                "|---|" + "---:|" * len(a.offset_profile),
                "| correlation | " + " | ".join(_fmt(a.offset_profile[k]) for k in sorted(a.offset_profile)) + " |",
                "",
            ]
        out += [
            "| rows | text lead | meaning | evidence | corr (this lead) | corr (as written) | confidence |",
            "|---|---:|---|---:|---:|---:|---|",
        ]
        for seg in a.segments:
            if seg.offset == 0:
                meaning = "paired correctly"
            elif seg.confidence == "boundary":
                meaning = "row at a break; its own transcript is probably missing from the manifest"
            else:
                meaning = f"row i holds the transcript of clip i{seg.offset:+d}"
            out.append(
                f"| {seg.start}–{seg.end} ({seg.rows}) | {seg.offset:+d} | {meaning} | {seg.evidence:.1f} "
                f"| {_fmt(seg.corr_here)} | {_fmt(seg.corr_zero)} | {seg.confidence} |"
            )
        out += [
            "",
            f"Rate model: log(chars) = {a.rate_intercept:.3f} + {a.rate_slope:.3f}·log(seconds), "
            f"robust SD {a.rate_scale:.3f}. Evidence = cost under the manifest's pairing minus cost "
            "under the detected lead, summed over the segment.",
            "",
        ]
    elif result.alignment_error:
        out += ["## Alignment", "", f"Skipped: {result.alignment_error}", ""]

    if result.issues:
        out += ["## Checks", "", "| check | severity | rows | examples |", "|---|---|---:|---|"]
        groups = defaultdict(list)
        for i in result.issues:
            groups[(i.code, i.severity)].append(i)
        order = {"error": 0, "warning": 1, "info": 2}
        for (code, sev), items in sorted(groups.items(), key=lambda kv: (order[kv[0][1]], -len(kv[1]))):
            ex = "; ".join(f"row {i.row}: {i.message}" for i in items[:examples]).replace("|", "\\|")
            out.append(f"| `{code}` | {sev} | {len(items)} | {ex} |")
        out.append("")
    return "\n".join(out)


def to_terminal(result: ScanResult) -> str:
    s = result.summary()
    lines = [verdict(result), ""]
    lines.append(f"rows {s['rows']}  hours {s['hours']}  evidence {s['alignment_mode'] or '-'}")
    a = result.alignment
    if a is not None:
        prof = "  ".join(f"{k:+d}:{_fmt(a.offset_profile[k])}" for k in sorted(a.offset_profile))
        lines.append(f"duration~length correlation by text lead: {prof}")
        for seg in a.segments:
            tag = "ok " if seg.offset == 0 else f"{seg.offset:+d} "
            lines.append(
                f"  rows {seg.start:>6}-{seg.end:<6} lead {tag} evidence {seg.evidence:>8.1f}  {seg.confidence}"
            )
    if s["issues_by_code"]:
        lines.append("")
        lines.append("checks: " + ", ".join(f"{k}={v}" for k, v in s["issues_by_code"].items()))
    return "\n".join(lines)

"""Command line interface: ``clipshift scan | repair | demo``."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile

from . import __version__
from .manifest import ColumnMap, load_manifest
from .report import to_markdown, to_terminal
from .scan import repair, scan, write_jsonl


def _add_input(p: argparse.ArgumentParser) -> None:
    p.add_argument("manifest", help="NeMo JSONL, JSON list, CSV or TSV (Common Voice) manifest")
    p.add_argument("--format", choices=["jsonl", "json", "csv", "tsv"], help="override format detection")
    p.add_argument("--audio-col"), p.add_argument("--text-col"), p.add_argument("--duration-col")
    p.add_argument("--pred-col", help="ASR hypothesis column (pred_text, whisper_text, ...)")
    p.add_argument("--speaker-col"), p.add_argument("--split-col")
    p.add_argument("--sort", choices=["manifest", "natural"], default="manifest",
                   help="row order to check: as written, or natural sort of audio file names "
                        "(use for mirrors that reordered rows but kept file names)")
    p.add_argument("--audio-root", help="directory that relative audio paths are under")
    p.add_argument("--probe-audio", action="store_true",
                   help="open audio files: real durations, missing/corrupt files, clipping, silence, sample rates")
    p.add_argument("--no-hypotheses", action="store_true", help="ignore the ASR hypothesis column")
    p.add_argument("--max-offset", type=int, default=3, help="largest shift to test in either direction (default 3)")
    p.add_argument("--switch-penalty", type=float, help="cost of a new segment (default 6, or 4 with hypotheses)")


def _run_scan(args):
    cols = ColumnMap(audio=args.audio_col, text=args.text_col, duration=args.duration_col,
                     pred_text=args.pred_col, speaker=args.speaker_col, split=args.split_col)
    rows = load_manifest(args.manifest, args.format, cols)
    if not rows:
        sys.exit(f"{args.manifest}: no rows")
    return scan(rows, sort=args.sort, audio_root=args.audio_root, probe_audio=args.probe_audio,
                max_offset=args.max_offset, switch_penalty=args.switch_penalty,
                use_hypotheses=not args.no_hypotheses)


def cmd_scan(args) -> int:
    result = _run_scan(args)
    print(to_terminal(result))
    if args.md:
        with open(args.md, "w", encoding="utf-8") as fh:
            fh.write(to_markdown(result, os.path.basename(args.manifest)))
        print(f"\nwrote {args.md}")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(result.to_dict(), fh, ensure_ascii=False, indent=2)
        print(f"wrote {args.json}")
    if args.fail_on == "none":
        return 0
    s = result.summary()
    shifted = bool(result.alignment and any(
        seg.confidence in ("high", "medium") for seg in result.alignment.shifted_segments))
    if shifted:
        return 2
    if args.fail_on == "error" and s["issues_by_severity"].get("error"):
        return 1
    return 0


def cmd_repair(args) -> int:
    result = _run_scan(args)
    fixed, stats = repair(result, min_confidence=args.min_confidence, keep_unresolved=args.keep_unresolved)
    write_jsonl(fixed, args.out)
    print(to_terminal(result))
    print(f"\nrepair: {stats} -> {args.out}")
    return 0


def cmd_demo(args) -> int:
    from .synth import demo_manifest

    rows, truth = demo_manifest(n=args.rows, seed=args.seed)
    path = args.out or os.path.join(tempfile.gettempdir(), "clipshift_demo.jsonl")
    write_jsonl(rows, path)
    print(f"wrote synthetic manifest with injected shifts: {path}")
    print(f"ground truth: rows {truth.index(1)}+ lead +1, rows {truth.index(2)}+ lead +2\n")
    ns = argparse.Namespace(manifest=path, format=None, audio_col=None, text_col=None, duration_col=None,
                            pred_col=None, speaker_col=None, split_col=None, sort="manifest",
                            audio_root=None, probe_audio=False, no_hypotheses=not args.with_hypotheses,
                            max_offset=3, switch_penalty=None)
    print(to_terminal(_run_scan(ns)))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="clipshift",
                                 description="Find audio/transcript misalignment and data problems in speech datasets.")
    ap.add_argument("--version", action="version", version=f"clipshift {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("scan", help="check a manifest and print a report")
    _add_input(p)
    p.add_argument("--md", help="write a Markdown report")
    p.add_argument("--json", help="write a JSON report")
    p.add_argument("--fail-on", choices=["shift", "error", "none"], default="shift",
                   help="exit code for CI: 2 on a detected shift; with 'error' also 1 on error-level checks")
    p.set_defaults(func=cmd_scan)

    p = sub.add_parser("repair", help="write a manifest with shifted transcripts re-paired")
    _add_input(p)
    p.add_argument("--out", required=True, help="output JSONL")
    p.add_argument("--min-confidence", choices=["low", "medium", "high"], default="high")
    p.add_argument("--keep-unresolved", action="store_true",
                   help="keep rows whose transcript is missing from the manifest (flagged) instead of dropping them")
    p.set_defaults(func=cmd_repair)

    p = sub.add_parser("demo", help="generate a synthetic manifest with injected shifts and scan it")
    p.add_argument("--rows", type=int, default=1200)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--with-hypotheses", action="store_true", help="also use the simulated ASR hypotheses")
    p.add_argument("--out", help="where to write the demo manifest")
    p.set_defaults(func=cmd_demo)

    args = ap.parse_args(argv)
    try:
        return args.func(args)
    except (KeyError, ValueError, FileNotFoundError) as exc:
        print(f"clipshift: error: {exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())

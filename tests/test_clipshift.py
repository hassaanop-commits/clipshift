import json
import math
import struct
import wave

import pytest

from clipshift import detect_offsets, load_manifest, normalize_text, repair, scan
from clipshift.audio import probe
from clipshift.cli import main
from clipshift.synth import demo_manifest, inject_shift, make_dataset


def _write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_clean_manifest_has_no_shift():
    for seed in range(5):
        rows = make_dataset(n=600, seed=seed)
        res = detect_offsets([r["duration"] for r in rows], [r["text"] for r in rows])
        assert res.shifted_segments == []
        assert max(res.offset_profile, key=lambda k: res.offset_profile[k] or -1) == 0


def test_detects_dropped_row_mid_manifest():
    rows, truth = demo_manifest(n=1000, seed=3)
    res = detect_offsets([r["duration"] for r in rows], [r["text"] for r in rows])
    acc = sum(a == b for a, b in zip(res.offsets, truth)) / len(truth)
    assert acc > 0.98
    leads = [s.offset for s in res.shifted_segments if s.confidence == "high"]
    assert leads == [1, 2]


def test_whole_manifest_shifted():
    rows = make_dataset(n=500, seed=11)
    inject_shift(rows, 0, len(rows), 1)
    res = detect_offsets([r["duration"] for r in rows], [r["text"] for r in rows])
    assert res.offset_profile[1] > res.offset_profile[0]
    assert sum(1 for k in res.offsets if k == 1) > 480


def test_hypotheses_only_mode():
    rows, truth = demo_manifest(n=600, seed=5)
    res = detect_offsets([None] * len(rows), [r["text"] for r in rows], [r["pred_text"] for r in rows])
    assert res.mode == "hypothesis"
    assert sum(a == b for a, b in zip(res.offsets, truth)) / len(truth) > 0.98


def test_short_shifted_block_found_with_hypotheses():
    rows = make_dataset(n=800, seed=2)
    inject_shift(rows, 300, 330, -1)
    res = detect_offsets([r["duration"] for r in rows], [r["text"] for r in rows], [r["pred_text"] for r in rows])
    hit = [s for s in res.shifted_segments if s.offset == -1]
    assert hit and abs(hit[0].start - 300) <= 1 and abs(hit[0].end - 329) <= 1


def test_not_enough_evidence():
    with pytest.raises(ValueError):
        detect_offsets([None] * 20, ["a b c"] * 20)


def test_repair_restores_transcripts(tmp_path):
    clean = make_dataset(n=700, seed=9)
    broken = [dict(r) for r in clean]
    inject_shift(broken, 200, 700, 1)
    p = tmp_path / "m.jsonl"
    _write_jsonl(p, broken)
    result = scan(load_manifest(str(p)))
    fixed, stats = repair(result)
    assert stats["repaired"] > 480
    by_audio = {r["audio_filepath"]: r["text"] for r in fixed}
    correct = sum(by_audio[r["audio_filepath"]] == r["text"] for r in clean if r["audio_filepath"] in by_audio)
    assert correct / len(by_audio) > 0.99


def test_natural_sort_and_tsv(tmp_path):
    rows = make_dataset(n=300, seed=4)
    p = tmp_path / "cv.tsv"
    lines = ["path\tsentence\tduration"]
    for r in reversed(rows):  # written out of order; file names keep the true order
        lines.append(f"{r['audio_filepath']}\t{r['text']}\t{r['duration']}")
    p.write_text("\n".join(lines), encoding="utf-8")
    result = scan(load_manifest(str(p)), sort="natural")
    assert result.alignment.shifted_segments == []


def _tone(path, seconds, amp=0.3, sr=16000):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(sr)
        frames = b"".join(
            struct.pack("<h", int(max(-1, min(1, amp * math.sin(i / 8))) * 32767)) for i in range(int(seconds * sr))
        )
        w.writeframes(frames)


def test_audio_probe_and_lints(tmp_path):
    _tone(tmp_path / "a.wav", 1.0)
    _tone(tmp_path / "b.wav", 1.0, amp=3.0)  # clipped
    _tone(tmp_path / "c.wav", 1.0, amp=0.0001)  # near silent
    info = probe(str(tmp_path / "a.wav"))
    assert info.ok and abs(info.duration - 1.0) < 1e-6 and info.sample_rate == 16000
    rows = [
        {"audio_filepath": "a.wav", "text": "hello there 2024", "duration": 2.5},
        {"audio_filepath": "b.wav", "text": "hello", "duration": 1.0},
        {"audio_filepath": "c.wav", "text": "", "duration": 1.0},
        {"audio_filepath": "missing.wav", "text": "x", "duration": 1.0},
    ]
    p = tmp_path / "m.jsonl"
    _write_jsonl(p, rows)
    result = scan(load_manifest(str(p)), audio_root=str(tmp_path), probe_audio=True)
    codes = {(i.row, i.code) for i in result.issues}
    assert (0, "duration_mismatch") in codes
    assert (0, "unnormalized_text") in codes
    assert (1, "clipping") in codes
    assert (2, "near_silent") in codes and (2, "empty_text") in codes
    assert (3, "missing_audio") in codes
    assert result.alignment is None  # too few rows: reported, not crashed


def test_normalize_text_is_script_agnostic():
    assert normalize_text("Hello,  WORLD!") == "hello world"
    assert normalize_text("سلام، دنیا!") == "سلام دنیا"
    assert normalize_text("مُحَمَّد") == "محمد"  # harakat removed


def test_cli_exit_codes(tmp_path, capsys):
    rows, _ = demo_manifest(n=500, seed=1)
    p = tmp_path / "m.jsonl"
    _write_jsonl(p, rows)
    assert main(["scan", str(p), "--md", str(tmp_path / "r.md")]) == 2
    assert "MISALIGNED" in (tmp_path / "r.md").read_text()
    clean = tmp_path / "clean.jsonl"
    _write_jsonl(clean, make_dataset(n=400, seed=1))
    assert main(["scan", str(clean)]) == 0
    assert main(["repair", str(p), "--out", str(tmp_path / "fixed.jsonl")]) == 0
    fixed = tmp_path / "fixed.jsonl"
    assert main(["scan", str(fixed)]) == 0

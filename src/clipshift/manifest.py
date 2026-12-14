"""Loading speech-dataset manifests (NeMo JSONL, Common Voice TSV, generic CSV)."""

from __future__ import annotations

import csv
import json
import os
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Iterable

AUDIO_KEYS = ("audio_filepath", "audio_path", "path", "audio", "file", "file_name", "filename", "wav")
TEXT_KEYS = ("text", "sentence", "transcript", "transcription", "normalized_text", "label")
DURATION_KEYS = ("duration", "dur", "duration_s", "seconds", "length")
PRED_KEYS = ("pred_text", "hypothesis", "hyp", "asr_text", "prediction", "whisper_text")
SPEAKER_KEYS = ("speaker", "speaker_id", "client_id", "spk", "spk_id")
SPLIT_KEYS = ("split", "subset", "partition")


@dataclass
class Row:
    """One utterance as written in the manifest."""

    index: int
    audio: str
    text: str
    duration: float | None = None
    pred_text: str | None = None
    speaker: str | None = None
    split: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)
    text_key: str = "text"  # column the transcript came from (used when writing repairs)


@dataclass
class ColumnMap:
    audio: str | None = None
    text: str | None = None
    duration: str | None = None
    pred_text: str | None = None
    speaker: str | None = None
    split: str | None = None


def _pick(keys: Iterable[str], forced: str | None, candidates: tuple[str, ...]) -> str | None:
    keys = list(keys)
    if forced:
        if forced not in keys:
            raise KeyError(f"column '{forced}' not found; available: {', '.join(keys)}")
        return forced
    lower = {k.lower(): k for k in keys}
    for c in candidates:
        if c in lower:
            return lower[c]
    return None


def _to_float(v: Any) -> float | None:
    if v is None or v == "":
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if f == f else None  # drop NaN


def _read_records(path: str, fmt: str | None) -> list[dict[str, Any]]:
    ext = os.path.splitext(path)[1].lower()
    fmt = fmt or {".jsonl": "jsonl", ".json": "json", ".tsv": "tsv", ".csv": "csv"}.get(ext, "jsonl")
    with open(path, encoding="utf-8-sig") as fh:
        if fmt == "jsonl":
            out = []
            for n, line in enumerate(fh, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{n}: invalid JSON ({exc.msg})") from None
            return out
        if fmt == "json":
            data = json.load(fh)
            if isinstance(data, dict):
                for key in ("data", "rows", "items", "utterances"):
                    if isinstance(data.get(key), list):
                        return data[key]
                raise ValueError("JSON object has no list under data/rows/items/utterances")
            return list(data)
        delim = "\t" if fmt == "tsv" else ","
        return list(csv.DictReader(fh, delimiter=delim, quoting=csv.QUOTE_MINIMAL if delim == "," else csv.QUOTE_NONE))


def load_manifest(path: str, fmt: str | None = None, columns: ColumnMap | None = None) -> list[Row]:
    """Read a manifest into :class:`Row` objects, guessing column names when not given."""
    records = _read_records(path, fmt)
    if not records:
        return []
    columns = columns or ColumnMap()
    keys = list(records[0].keys())
    a = _pick(keys, columns.audio, AUDIO_KEYS)
    t = _pick(keys, columns.text, TEXT_KEYS)
    if a is None or t is None:
        raise KeyError(
            "could not find audio/text columns (pass --audio-col/--text-col); "
            f"available: {', '.join(keys)}"
        )
    d = _pick(keys, columns.duration, DURATION_KEYS)
    p = _pick(keys, columns.pred_text, PRED_KEYS)
    s = _pick(keys, columns.speaker, SPEAKER_KEYS)
    sp = _pick(keys, columns.split, SPLIT_KEYS)
    rows = []
    for i, r in enumerate(records):
        rows.append(
            Row(
                index=i,
                audio=str(r.get(a) or ""),
                text=str(r.get(t) or ""),
                duration=_to_float(r.get(d)) if d else None,
                pred_text=(str(r.get(p)) if r.get(p) not in (None, "") else None) if p else None,
                speaker=(str(r.get(s)) if r.get(s) not in (None, "") else None) if s else None,
                split=(str(r.get(sp)) if r.get(sp) not in (None, "") else None) if sp else None,
                raw=r,
                text_key=t,
            )
        )
    return rows


_NUM = re.compile(r"(\d+)")


def natural_key(path: str) -> list[Any]:
    """Sort key so that clip_2.wav comes before clip_10.wav."""
    name = path.replace("\\", "/")
    return [int(tok) if tok.isdigit() else tok.lower() for tok in _NUM.split(name)]


def normalize_text(text: str) -> str:
    """Lower-case, NFKC, punctuation and symbols removed, whitespace collapsed.

    Script-agnostic on purpose: works for Latin, Arabic, Urdu, Devanagari and CJK text.
    """
    text = unicodedata.normalize("NFKC", text).lower()
    out = []
    for ch in text:
        cat = unicodedata.category(ch)
        if cat[0] in ("P", "S", "C") and not ch.isspace():
            out.append(" ")
        elif cat == "Mn":  # diacritics / harakat: keep text length comparable across annotators
            continue
        else:
            out.append(ch)
    return " ".join("".join(out).split())


def text_units(text: str) -> int:
    """Spoken-length proxy: non-space characters after normalization."""
    return sum(1 for ch in normalize_text(text) if not ch.isspace())

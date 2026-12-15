"""Test helpers that build small ju export folders and seimon projects under tmp_path."""

import json
import wave
from pathlib import Path

from seimon.features.ju_import.service import new_empty_project
from seimon.features.script.repository import ScriptRepository
from seimon.features.script.service import create_project


class FakeClock:
    """Deterministic incrementing fake clock."""

    def __init__(self) -> None:
        self._step = 0

    def now_iso(self) -> str:
        self._step += 1
        return f"2026-12-15T10:00:{self._step:02d}+09:00"


def write_wav(
    path: Path,
    duration_sec: float = 0.3,
    *,
    sample_rate: int = 16000,
    channels: int = 1,
    fill: bytes = b"\x01\x00",
) -> None:
    """Write a short 16-bit PCM WAV using the standard wave module."""
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = int(round(duration_sec * sample_rate))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(fill * frames * channels)


def manifest_line(ju_id: str, text: str | None = None, **overrides: object) -> dict[str, object]:
    obj: dict[str, object] = {
        "source": "ju",
        "id": ju_id,
        "file_name": f"audio/{ju_id}.wav",
        "transcription": text if text is not None else f"発話 {ju_id}",
        "recorded_at": "2026-12-01T10:00:00Z",
        "split": "train",
        "duration_ms": 300,
    }
    obj.update(overrides)
    return obj


def make_ju_export(
    root: Path,
    entries: list[dict[str, object]],
    *,
    wavs: list[str] | None = None,
) -> Path:
    """Create a ju export folder with ju_manifest.jsonl and 0.3 s WAVs for each entry id."""
    root.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(e, ensure_ascii=False) for e in entries]
    (root / "ju_manifest.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    ids = wavs if wavs is not None else [str(e["id"]) for e in entries]
    for ju_id in ids:
        write_wav(root / "audio" / f"{ju_id}.wav")
    return root


def make_script_project(project_dir: Path, texts: list[str] | None = None) -> None:
    """Create a script-based project with pending utterances."""
    project = create_project(texts or ["台本の一行目"], "demo", "ja", FakeClock())
    ScriptRepository().save_new_project(project_dir, project)


def make_empty_project(project_dir: Path) -> None:
    ScriptRepository().save_new_project(
        project_dir, new_empty_project("demo", "ja", "2026-12-01T00:00:00+09:00")
    )


def read_project_json(project_dir: Path) -> dict:
    return json.loads((project_dir / "project.json").read_text(encoding="utf-8"))

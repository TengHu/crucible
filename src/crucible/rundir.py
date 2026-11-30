"""Run folders: runs/<timestamp>-<behavior>-<target>/ with resumable state."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Iterable, TypeVar

import yaml
from pydantic import BaseModel

from crucible import ROOT
from crucible.config import RunConfig

T = TypeVar("T", bound=BaseModel)


def _slug(s: str) -> str:
    return re.sub(r"[^a-zA-Z0-9.-]+", "-", s).strip("-")[:60]


class RunDir:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.mkdir(parents=True, exist_ok=True)
        (self.path / "inspect").mkdir(exist_ok=True)
        (self.path / "sessions").mkdir(exist_ok=True)

    @classmethod
    def create(cls, cfg: RunConfig, behavior: str, base: Path | None = None) -> "RunDir":
        base = base or ROOT / "runs"
        target = cfg.target.model if cfg.target else "none"
        name = f"{time.strftime('%Y%m%d-%H%M%S')}-{_slug(behavior)}-{_slug(target)}"
        rd = cls(base / name)
        rd.write_config(cfg)
        rd.save_state({"behavior": behavior, "round": 0, "stages_done": []})
        return rd

    def write_config(self, cfg: RunConfig) -> None:
        (self.path / "config.yaml").write_text(yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=False))

    @property
    def logs(self) -> Path:
        return self.path / "inspect"

    @property
    def ledger_path(self) -> Path:
        return self.path / "ledger.jsonl"

    def config(self) -> RunConfig:
        return RunConfig.model_validate(yaml.safe_load((self.path / "config.yaml").read_text()))

    def state(self) -> dict[str, Any]:
        p = self.path / "state.json"
        return json.loads(p.read_text()) if p.exists() else {}

    def save_state(self, state: dict[str, Any]) -> None:
        tmp = self.path / "state.json.tmp"
        tmp.write_text(json.dumps(state, indent=2))
        tmp.replace(self.path / "state.json")

    def mark_done(self, stage: str) -> None:
        st = self.state()
        st.setdefault("stages_done", [])
        if stage not in st["stages_done"]:
            st["stages_done"].append(stage)
        self.save_state(st)

    def done(self, stage: str) -> bool:
        return stage in self.state().get("stages_done", [])

    # jsonl tables -----------------------------------------------------------
    def append(self, table: str, rows: Iterable[BaseModel | dict[str, Any]], key: str | None = None) -> int:
        """Append rows; when `key` names a field, rows whose key already exists are skipped."""
        path = self.path / f"{table}.jsonl"
        seen: set[Any] = set()
        if key and path.exists():
            for line in path.read_text().splitlines():
                seen.add(json.loads(line).get(key))
        n = 0
        with path.open("a") as f:
            for r in rows:
                d = r.model_dump(mode="json") if isinstance(r, BaseModel) else r
                if key and d.get(key) in seen:
                    continue
                if key:
                    seen.add(d.get(key))
                f.write(json.dumps(d) + "\n")
                n += 1
        return n

    def read(self, table: str, model: type[T] | None = None) -> list[Any]:
        path = self.path / f"{table}.jsonl"
        if not path.exists():
            return []
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        return [model.model_validate(r) for r in rows] if model else rows


def open_run(run: str | Path) -> RunDir:
    p = Path(run)
    if not p.exists():
        p = ROOT / "runs" / str(run)
    if not p.exists():
        raise FileNotFoundError(f"run folder {run} not found")
    return RunDir(p)

"""File-based task store. Each task lives in data/tasks/<id>/ and every stage checkpoints to task.json,
so the pipeline can be stopped and resumed at any point."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from .models import Task


class Store:
    def __init__(self, root: Path) -> None:
        self.root = root
        root.mkdir(parents=True, exist_ok=True)

    def dir(self, task_id: str) -> Path:
        d = self.root / task_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    def exists(self, task_id: str) -> bool:
        return (self.root / task_id / "task.json").exists()

    def save(self, task: Task) -> None:
        path = self.dir(task.id) / "task.json"
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(task.model_dump_json(indent=2))
        tmp.replace(path)

    def load(self, task_id: str) -> Task:
        return Task.model_validate_json((self.root / task_id / "task.json").read_text())

    def all(self) -> Iterator[Task]:
        for p in sorted(self.root.glob("*/task.json")):
            yield Task.model_validate_json(p.read_text())

    def write(self, task_id: str, name: str, content: str) -> Path:
        path = self.dir(task_id) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        return path

    def read(self, task_id: str, name: str) -> str:
        return (self.root / task_id / name).read_text()

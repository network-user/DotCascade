"""Удаляет веса уже отработавших ячеек, когда следующему шагу не хватает диска.

Списки живут в памяти одного прогона. Удаляется только путь, который ячейка
сама зарегистрировала и который лежит в models, venvs или third_party.
Каталог результатов, исходники, Qwen3-4B, Qwen3-8B, Qwen3-14B, Silero, GigaAM,
Qwen3-ASR, окружение каскада и llama.cpp не регистрируются. Каталог репозитория speech
(<owner>--<name>) общий для нескольких квантов, поэтому снимается только
вложенный каталог одного файла.
"""

from __future__ import annotations

import shutil
import sys
from collections.abc import Callable
from pathlib import Path

GIB = 1024 ** 3
# Ниже этого запаса отработавшие ячейки снимаются даже без новой загрузки:
# каскаду и журналу нужно куда писать, когда диск уже забит весами.
WORKING_FREE_BYTES = 8 * GIB

_BLOCKED_FILE_NAMES = frozenset({
    "Qwen3-4B-Q4_K_M.gguf",
    "Qwen3-8B-Q4_K_M.gguf",
    "Qwen3-14B-Q4_K_M.gguf",
    "silero_v5_6_ru.pt",
    "silero-v5_6_ru.pt",
})
_BLOCKED_PARTS = frozenset({"gigaam", "cascade", "llama.cpp"})

_STORE: "Store | None" = None


class Store:
    """Реестр путей одного прогона. Тест собирает свой, прогон берёт общий."""

    def __init__(self, models: Path, venvs: Path, third_party: Path) -> None:
        self.models = models
        self.venvs = venvs
        self.third_party = third_party
        self.finished: list[str] = []
        self.paths: dict[str, list[Path]] = {}
        self._cleared: set[str] = set()

    def reset(self) -> None:
        self.finished.clear()
        self.paths.clear()
        self._cleared.clear()

    def register(self, run_id: str, paths: list[Path]) -> None:
        if not run_id:
            return
        bucket = self.paths.setdefault(run_id, [])
        for path in paths:
            try:
                resolved = path.resolve()
            except OSError:
                continue
            if not self._allowed(resolved):
                print(f"cpu-prepare: не удаляю {path}: это не веса одной ячейки", file=sys.stderr)
                continue
            if resolved not in bucket:
                bucket.append(resolved)

    def mark_finished(self, run_id: str) -> None:
        if run_id and run_id not in self.finished:
            self.finished.append(run_id)

    def reclaim_until(
        self,
        minimum_free_bytes: int,
        anchor: Path | None = None,
        measure: Callable[[Path], int] | None = None,
    ) -> list[str]:
        """Снимает ячейки в порядке завершения, пока свободно не станет не меньше порога."""
        probe = anchor or self.models
        read_free = measure or _disk_free
        try:
            free = read_free(probe)
        except OSError as exc:
            print(f"cpu-prepare: не удалось проверить диск: {exc}", file=sys.stderr)
            return []
        if free >= minimum_free_bytes:
            return []
        removed: list[str] = []
        for run_id in self.finished:
            if free >= minimum_free_bytes:
                break
            if run_id in self._cleared:
                continue
            freed, deleted = self._delete_run(run_id)
            self._cleared.add(run_id)
            if not deleted:
                continue
            try:
                free = read_free(probe)
            except OSError as exc:
                print(f"cpu-prepare: не удалось проверить диск после {run_id}: {exc}", file=sys.stderr)
                removed.append(run_id)
                break
            print(
                f"cpu-prepare: удалены веса {run_id}, освобождено {freed / GIB:.2f} GiB, "
                f"свободно {free / GIB:.1f} GiB",
                file=sys.stderr,
            )
            removed.append(run_id)
        return removed

    def _delete_run(self, run_id: str) -> tuple[int, bool]:
        freed = 0
        deleted = False
        for path in self.paths.get(run_id, []):
            if not path.exists() and not path.is_symlink():
                continue
            if not self._allowed(path):
                print(f"cpu-prepare: не удаляю {path}: это не веса одной ячейки", file=sys.stderr)
                continue
            size = _tree_bytes(path)
            try:
                if path.is_symlink() or path.is_file():
                    path.unlink()
                else:
                    shutil.rmtree(path)
            except OSError as exc:
                print(f"cpu-prepare: не удалось удалить {path}: {exc}", file=sys.stderr)
                continue
            self._remove_empty_parents(path)
            freed += size
            deleted = True
        return freed, deleted

    def _remove_empty_parents(self, path: Path) -> None:
        parent = path.parent
        roots = self._roots()
        while True:
            try:
                resolved = parent.resolve()
            except OSError:
                return
            if resolved in roots or not parent.exists():
                return
            if not self._allowed(parent):
                return
            try:
                next(parent.iterdir())
            except StopIteration:
                try:
                    parent.rmdir()
                except OSError:
                    return
            except OSError:
                return
            else:
                return
            parent = parent.parent

    def _allowed(self, path: Path) -> bool:
        if self._protected(path):
            return False
        for root in self._roots():
            if path == root:
                return False
            try:
                path.relative_to(root)
            except ValueError:
                continue
            return True
        return False

    def _protected(self, path: Path) -> bool:
        if path.name in _BLOCKED_FILE_NAMES:
            return True
        if _BLOCKED_PARTS.intersection(path.parts):
            return True
        for part in path.parts:
            lowered = part.lower()
            if "qwen3-asr" in lowered or "silero-vad" in lowered:
                return True
        try:
            relative = path.relative_to(self.models.resolve())
        except (OSError, ValueError):
            return False
        # speech pull кладёт кванты одной модели в соседние каталоги SHA-256.
        return len(relative.parts) == 1 and "--" in relative.parts[0]

    def _roots(self) -> tuple[Path, ...]:
        found: list[Path] = []
        for root in (self.models, self.venvs, self.third_party):
            try:
                found.append(root.resolve())
            except OSError:
                continue
        return tuple(found)


def _disk_free(path: Path) -> int:
    return shutil.disk_usage(path).free


def _tree_bytes(path: Path) -> int:
    if path.is_symlink():
        return 0
    if path.is_file():
        try:
            return path.stat().st_size
        except OSError:
            return 0
    total = 0
    for child in path.rglob("*"):
        if child.is_symlink() or not child.is_file():
            continue
        try:
            total += child.stat().st_size
        except OSError:
            continue
    return total


def _default() -> Store:
    global _STORE
    if _STORE is None:
        from bench.cpu_prepare import MODELS, THIRD_PARTY, VENVS

        _STORE = Store(MODELS, VENVS, THIRD_PARTY)
    return _STORE


def reset() -> None:
    _default().reset()


def register(run_id: str, paths: list[Path]) -> None:
    _default().register(run_id, paths)


def mark_finished(run_id: str) -> None:
    _default().mark_finished(run_id)


def reclaim_until(
    minimum_free_bytes: int,
    anchor: Path,
    measure: Callable[[Path], int] | None = None,
) -> list[str]:
    return _default().reclaim_until(minimum_free_bytes, anchor, measure)

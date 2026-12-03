"""Командная строка прогона.

Из каталога app:
    python -m bench list
    python -m bench gpu-plan
    python -m bench check --profile gpu-instance
    python -m bench run --profile local --turns <папка> --out ..\\out\\bench\\local
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from bench.catalog import CatalogError
from bench.lowcostgpu import plan_text
from bench.runner import BenchError, describe, execute, tool_status

REPO_ROOT = Path(__file__).resolve().parents[2]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Офлайн-прогон звонка Деда Мороза")
    sub = parser.add_subparsers(dest="command", required=True)

    list_cmd = sub.add_parser("list", help="показать профили и прогоны")
    list_cmd.add_argument("--profile", default="")

    sub.add_parser("gpu-plan", help="напечатать команды LowCostGPU, ничего не арендуя")

    check = sub.add_parser("check", help="проверить, видны ли программы профиля")
    check.add_argument("--profile", required=True)

    run = sub.add_parser("run", help="прогнать WAV-реплики выбранным профилем")
    run.add_argument("--profile", required=True)
    run.add_argument("--turns", required=True, type=Path)
    run.add_argument("--card", type=Path, default=REPO_ROOT / "app" / "bench" / "demo-card.json")
    run.add_argument("--out", type=Path, default=REPO_ROOT / "out" / "bench")
    run.add_argument(
        "--allow-missing",
        action="store_true",
        help="нулевой код выхода, если ячейки нет на машине; ошибка модели всё равно роняет код",
    )

    args = parser.parse_args(argv)
    try:
        if args.command == "list":
            print(describe(args.profile or None))
            return 0
        if args.command == "gpu-plan":
            print(plan_text())
            return 0
        if args.command == "check":
            print("\n".join(tool_status(args.profile)))
            return 0
        return execute(args.profile, args.turns, args.card, args.out, args.allow_missing)
    except (CatalogError, BenchError) as exc:
        print(f"bench: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

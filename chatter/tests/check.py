#!/usr/bin/env -S uv run
"""Run the in-process checks. Does not bind a port. Prints ok at the end.

Each test module lists its tests by definition: every test_* function,
run in order, with asyncio.run for a coroutine function. An argument
names one module to run: ./tests/check.py pages runs tests/test_pages.py.
"""

from __future__ import annotations

import asyncio
import importlib
import inspect
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

MODULES = ["config", "conversation", "compact", "compact_page", "pages"]


def run_module(name):
    module = importlib.import_module(f"tests.test_{name}")
    count = 0
    for attr, value in vars(module).items():
        if not attr.startswith("test_") or not inspect.isfunction(value):
            continue
        if value.__module__ != module.__name__:
            continue
        if inspect.iscoroutinefunction(value):
            asyncio.run(value())
        else:
            value()
        count += 1
    return count


def main(argv):
    names = argv or MODULES
    unknown = [name for name in names if name not in MODULES]
    if unknown:
        sys.exit(f"unknown test module: {' '.join(unknown)}; choose from {' '.join(MODULES)}")
    total = 0
    for name in names:
        total += run_module(name)
    print("ok")


if __name__ == "__main__":
    main(sys.argv[1:])

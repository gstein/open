#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "quart>=0.19",
#   "PyYAML>=6.0.1",
#   "python-box>=7.4.1,<8",
#   "asfpy>=0.61",
#   "httpx>=0.27",
#   "ezt>=1.1,<2",
# ]
# ///
"""Chatter — local Quart chat server.

  cp config.yaml.example config.yaml   # then put the OpenRouter key in
  ./main.py
"""

from __future__ import annotations

import logging
import pathlib

import yaml
from box import Box

from chatter import APP, configure

_LOGGER = logging.getLogger(__name__)
THIS_DIR = pathlib.Path(__file__).resolve().parent
DATE_FORMAT = "%Y-%m-%d %H:%M:%S%z"

_cfg_path = THIS_DIR / "config.yaml"
if not _cfg_path.is_file():
    raise SystemExit("Missing config.yaml next to main.py. Copy config.yaml.example and edit it.")
CFG = Box(yaml.safe_load(open(_cfg_path)))


def create_app():
    """Open SQLite, configure APP, import the routes. CFG is already loaded."""
    from chatter import compact_page  # noqa: F401  its routes register on import
    from chatter import db as dbmod
    from chatter import pages
    from chatter import prompts

    pages.validate_cfg(CFG)
    _ = prompts.load_prompts()
    dbmod.open_db(CFG.sqlite)
    configure(CFG)
    return APP


def main():
    logging.basicConfig(
        level=logging.INFO,
        style="{",
        format="[{asctime}|{levelname}|{name}] {message}",
        datefmt=DATE_FORMAT,
    )
    create_app()
    host = CFG.http.host
    port = int(CFG.http.port)
    _LOGGER.info(f"Chatter on http://{host}:{port}")
    APP.run(host=host, port=port)


if __name__ == "__main__":
    main()

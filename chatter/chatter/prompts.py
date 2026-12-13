"""System prompts from the prompts/ directory.

Each *.md file is one prompt. YAML front matter holds the dropdown label.
The rest of the file is the system message.
"""

from __future__ import annotations

import logging
import pathlib

import yaml
from box import Box

_LOGGER = logging.getLogger(__name__)
THIS_DIR = pathlib.Path(__file__).resolve().parent
PROMPTS_DIR = THIS_DIR.parent / "prompts"


def load_prompts(directory: pathlib.Path | None = None) -> list[Box]:
    """Read every *.md file. Fail if the directory is missing, empty, or a file is malformed.

    Returned in filename order. id is the stem, title is the front-matter label,
    text is the markdown body.
    """
    directory = pathlib.Path(directory) if directory else PROMPTS_DIR
    if not directory.is_dir():
        raise SystemExit(f"Missing prompts directory: {directory}")
    files = sorted(path for path in directory.glob("*.md") if not path.name.startswith("_"))
    if not files:
        raise SystemExit(f"No prompts in {directory}")
    prompts = []
    titles = []
    for path in files:
        title, text = _read(path)
        if title in titles:
            raise SystemExit(f"duplicate prompt title: {title}")
        titles.append(title)
        prompts.append(Box(id=path.stem, title=title, text=text))
    _LOGGER.info(f"Loaded {len(prompts)} prompts from {directory}")
    return prompts


class OperatorPromptError(Exception):
    """An operator-supplied prompt file is missing or malformed."""


def load_named(directory: pathlib.Path, filename: str) -> str:
    """Read one operator-supplied prompt from disk. The filename is fixed.

    Called on each extraction. Reading the file is cheap next to the model call.
    A name starting with _ is never offered in the new-conversation dropdown.
    """
    path = pathlib.Path(directory) / filename
    if not path.is_file():
        raise OperatorPromptError(f"{filename} is missing from {directory}")
    try:
        _title, text = _read(path)
    except SystemExit as e:
        raise OperatorPromptError(str(e)) from e
    return text


def _read(path: pathlib.Path) -> tuple[str, str]:
    raw = path.read_text()
    if not raw.startswith("---\n"):
        raise SystemExit(f"{path.name} needs a title in front matter")
    end = raw.find("\n---\n", 4)
    if end < 0:
        raise SystemExit(f"{path.name} needs a title in front matter")
    header = yaml.safe_load(raw[4:end])
    if not isinstance(header, dict) or "title" not in header:
        raise SystemExit(f"{path.name} needs a title in front matter")
    title = str(header["title"]).strip()
    text = raw[end + 5:].strip()
    if not title or not text:
        raise SystemExit(f"{path.name} needs a title and prompt text")
    return title, text

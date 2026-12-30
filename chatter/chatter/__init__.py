"""Local chat server. Quart, SQLite, OpenRouter.

APP is the one Quart application. Route modules import it and decorate
their functions on it, so importing chatter.pages registers the routes.
configure() attaches the configuration, the Compactor, and the
per-process state.
"""

from __future__ import annotations

import quart

APP = quart.Quart("chatter", static_folder=None)


def configure(cfg, prompts_dir=None, transport=None):
    """Attach cfg and fresh per-process state to APP.

    prompts_dir, when given, replaces the prompts/ directory next to the
    package; tests point it at a temporary one. transport is an httpx
    transport for tests, or None for the network. Calling this again
    resets the running-compaction guard and the prompt tweaks.
    """
    from chatter import compact
    from chatter import prompts

    APP.secret_key = cfg.secret_key
    APP.cfg = cfg
    APP.prompts_dir = prompts_dir
    APP.http_transport = transport
    APP.compactor = compact.Compactor(cfg, prompts_dir or prompts.PROMPTS_DIR, transport)
    APP.compacting = set()
    APP.tweaks = {}

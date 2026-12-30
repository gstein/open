"""Local chat server. Quart, SQLite, OpenRouter.

APP is the one Quart application. Route modules import it and decorate
their functions on it, so importing chatter.pages registers the routes.
configure() attaches the configuration and the per-process state.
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
    APP.secret_key = cfg.secret_key
    APP.cfg = cfg
    APP.prompts_dir = prompts_dir
    APP.http_transport = transport
    APP.compacting = set()
    APP.tweaks = {}

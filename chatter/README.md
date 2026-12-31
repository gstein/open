# Chatter

A small web app for one person to build a story by talking with a
persona of their own writing. You write a character into a prompt, then
chat or roleplay with it turn by turn, and the conversation becomes the
raw material for fiction: scenes, voices, the places a character goes
when pushed. Runs on your machine, keeps the log in SQLite, and talks to
the models through [OpenRouter](https://openrouter.ai/).

The chat part is small. Most of the code is about keeping a long story
coherent: a conversation that runs for hundreds of turns outgrows what a
model can hold, so older replies are compacted into digests, made once
and stored, and the model is sent those in place of the replies they
folded. Who is present, where they are, what has changed: that is what
the digests carry forward. See [docs/compact.md](docs/compact.md).

Quart, [ezt](https://github.com/gstein/ezt) templates, Bootstrap from the
jsDelivr CDN, SQLite, httpx. Python 3.11+, run in place with
[uv](https://docs.astral.sh/uv/).

## Running it

```
cp config.yaml.example config.yaml   # put your OpenRouter key in
./main.py
```

Listens on http://127.0.0.1:8765 unless `config.yaml` says otherwise.
`config.yaml.example` documents every setting: the key, the SQLite path,
the models offered in the dropdown, the model that drafts character
sheets, and the compaction sizes. `config.yaml` itself is not committed.

## Personas

A persona is a markdown file in `prompts/`. Its front matter gives the
title shown in the menu; the rest of the file is the system prompt: who
the character is, how they speak, what they know, where the story opens.
The one in the repository, `prompts/john.md`, is a handyman who runs a
help line, a small example of a voice:

```
---
title: John the handyman
---

You are John ...
```

Add your own alongside it. Files whose names start with `_` are not
personas; they are the three operator prompts the app itself uses, for
character extraction and the two layers of compaction, and are not
offered in the menu. Everything in `prompts/` except the sample is
ignored by git, since a persona tends to be personal.

A new conversation copies the chosen persona's text onto its own row.
Editing the file later does not change conversations already begun.

## What you can do

- **Chat.** Pick a model for each turn from the dropdown. The page
  remembers the model of the latest reply.
- **Tweak.** A second system line for one conversation, edited at any
  time, sent after the persona. For steering without rewriting the
  persona. A fork keeps it only while it keeps the same persona.
- **Edit a message.** Rewrite one of your lines as a new conversation
  cut before it, under the same or another persona and model, and get a
  fresh reply. The original is untouched, so a scene can be tried
  several ways.
- **Regenerate a reply.** A new conversation cut before that reply, with
  a new reply from the model you choose.
- **Fork from a message.** A new conversation cut at that message, under
  another persona. From one of your lines it writes the next reply; from
  a reply it waits for your next line. Branch the story where it could
  have gone another way.
- **Duplicate.** The whole conversation under another persona.
- **Extract a character.** Someone who arrived during the story can be
  drafted into a character sheet of their own, to become the next
  persona. Shown once, not stored.
- **Compact.** The compaction page shows the next request's size against
  the model's threshold, what is ready to compact, and the health of
  every digest. Compaction runs when you press the button and you review
  what came back.

Forks never copy messages. Each message stays on the conversation that
wrote it, and a fork's log is its parent's up to the cut plus its own.

## The data

Everything is in the SQLite file named in `config.yaml`, `chats.db` next
to `main.py` by default. `schema.sql` describes the tables. Another
program can open the file; stop the server first unless you know it is
not being written.

## Contributing

Tests and lint come from `pyproject.toml`:

```
uv run pytest
uv run ruff check .
```

[AGENTS.md](AGENTS.md) fixes the vocabulary and the working rules, for
people and for coding agents alike. Read it before changing anything
about compaction, and use its words.

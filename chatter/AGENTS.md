# Chatter: notes for agents

A local chat server: Quart, ezt templates, SQLite, httpx to OpenRouter.
One user. Compaction folds old messages into smaller digests so the
request to the chat model keeps fitting. This file fixes the words.

The chat is small; compaction is most of the code, and the reason it has
a page of its own. [docs/compact.md](docs/compact.md) explains why it is
built the way it is: ranges, anchors, priors, the raw tail, what gather
sends, and how the page measures it. Read that before touching anything
it describes.

## Glossary

Use these words, in code, comments, docstrings, page text, commit
messages and conversation. One word per concept. When a name in the
code disagrees with this list, the list is right and the code is behind.

| Term | Meaning |
|---|---|
| **compact**, compaction | Replace older messages with something smaller so the request fits. The only verb for the act. |
| **compaction model** | The model that compacts, named in `config.compaction.model`. |
| **next send** | The request gather would build for a new turn now, measured in tokens. The budget section's big number. |
| **recent ratio** | Digest characters over the reply characters they folded, taken over the newest 20 L1 digests. The forecast uses it, since the lifetime ratio is stale. |
| **threshold** | The prompt count, per chat model, at which compaction is called for: `compact_threshold` on the model. A guide line, since compaction is manual. |
| **L1**, **L2** | The two layers of compaction. L2 compacts L1 digests. The L stands for layer. |
| **layer** | Which of the two a digest belongs to. Prose says "an L1 digest", never "first level". |
| **digest** | The stored result of one compaction call, at either layer. One row of the table. "L1 digest" or "L2 digest" when the layer matters. |
| **text** | A digest's content, a JSON object as the model returned it. |
| **range** | The messages one compaction call read, from `first_id` to the anchor. An L1 range is replies and the user lines among them; an L2 range is L1 digests and the user lines among them. |
| **anchor** | The last message of a range, the one the digest is keyed on. A digest is "anchored on" a message. |
| **prior** | The digest the call read as input, so its output continues it. None on an opening. |
| **folded** | A message a digest replaced, at either layer. The request omits it. |
| **raw** | A message sent as written. A raw reply is one no digest has folded. |
| **raw tail** | The newest messages, always raw. Its size, `raw_tail`, counts messages. |
| **ready** | A range outside the tail that is complete and can be compacted now. |
| **short** | An incomplete range outside the tail, short by N replies. |
| **done** | Nothing outside the tail is left to compact. |
| **opening**, **continuation** | The kind of the next L1 range: the first in a conversation, or one with a prior. |
| **gather** | Build the request for the chat model. Gather applies every digest whose whole range is in this conversation. |
| **walk** | The newest-first pass over a conversation's messages that gather and the selectors consume. |
| **reply** | An assistant message. |
| **user line** | A user message. |
| **conversation**, **fork**, **cut** | A fork is a conversation cut from another at a message. Messages stay on the conversation that wrote them. |
| **persona** | A prompt file in `prompts/`: the title in its front matter and the system prompt below. What a conversation is created from, and copied onto its row. |
| **character** | A figure inside the conversation, in the persona's text or arriving as the story goes. The extract tool drafts a character sheet for one, to become a persona. |
| **health** | The compaction page's chart of every L1 digest: its size as a share of the replies it folded, its repeated share, and its state. One column per digest, then one per ready range and one for the raw tail. |
| **review** | The compaction page's panel showing one digest beside its prior and its range, with the facts row. "Review a digest." |
| **carried over** | An item in a digest's list that is identical to an item in the prior's list of the same name. The review greys it. |
| **repeated** | The share of a digest's distinct five-word phrases that also occur in its prior's text, over every string in the JSON, lowercased. Computed on load. |
| **tweak** | A second system line, per conversation, sent after the locked prompt and editable at any time. Stored on the conversation row. A fork keeps it only when it keeps the prompt text. |

Words that are gone and must not come back: compress, compressor,
record, object, body, clump, span, group, prefix, previous, covered,
omitted, skipped, replaced, eligible, unfinished, leftover, "still
raw", "first level", "working window", assistants and users as nouns.

### Where the code still lags the glossary

- The `compactions` table and its columns `level`, `last_id` and
  `body`. A migration will rename them. Until then only three places
  read or write those names: `Conversation._applicable`, which turns a
  row into a digest, `Compactor._store`, and the test helper `_digest`.
- The keys in the request to the compaction model: `previous_record`,
  `exchanges`, `previous_l2`, `span`, `record`. They are the prompts'
  contract. Changing them means changing the prompt files.
- The note to the chat model in `conversation._DIGEST_NOTE` says
  "records". That is wording for the chat model, not this code.
- `prompt_texts.name` holds the prompt file name as it was when a
  digest was made, so old rows say `_compress.md` and `_L2_compress.md`.

## Working rules

- Everything under `prompts/` except `john.md` is private. Never
  read, print, grep the contents of, or copy those files. Listing
  names and sizes is fine. Conversation text and digest text are
  private too: prefer counts and sizes, and never put either in code,
  tests, commits or logs.
- `config.yaml` holds the OpenRouter key and is not committed.
- Discuss before changing. Small, consumable commits, one concept each.
  Show the full diff in the reply before every commit, since tool
  output is not visible to the reader. Do not push unless asked.
- Anything that touches `chats.db` needs the server stopped and a
  dated copy first, `chats.db.YYYY-MM-DD-stepN`, next to it.
- No Quart blueprints. Routes register on `chatter.APP` at import.
- Tests: `uv run pytest` passes. One file per module under test,
  `tests/test_<module>.py`, with shared helpers in `tests/support.py`;
  async tests need no marker. Lint: `uv run ruff check .` passes. Both
  tools and their settings come from `pyproject.toml`. Run both before
  every commit.
- Dependencies live in `pyproject.toml` alone, locked in `uv.lock`. The
  app is run in place with `uv run`, never built or installed.
- The git root is the parent directory, so paths in git are `chatter/...`.

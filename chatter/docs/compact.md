# Compaction

How chatter keeps a long conversation coherent when the whole log no
longer fits the chat model's useful context.

The words here are the ones in the glossary in [AGENTS.md](../AGENTS.md).
One word per concept; this document does not redefine them, it uses them.

## The problem

A story built turn by turn runs for hundreds of turns. Every turn sends
the system prompt and the log so far to the chat model, and the reply
comes back with a prompt token count. That count grows without bound,
and well before the model's published context limit the replies start to
smear: the model loses the thread, forgets who is in the room, repeats
itself, or contradicts something settled long ago. For fiction that is
fatal. A character who forgets what happened in chapter two is no longer
the same character.

Two things make this hard. Dropping old messages loses the facts they
carried. Summarising the whole log every turn is slow, costly, and
rewrites the past on every call, so the story drifts.

Chatter's answer is to fold older messages into **digests** that are made
once, stored, and sent in place of what they folded. The newest messages
always go as written, so the model has the exact recent exchange. Each
digest continues the one before it, so the folded past is one connected
account rather than a pile of unrelated summaries. And compaction is
manual: the person reads the page, sees what is ready, and presses the
button, then reviews what came back.

## The pieces

A **conversation** is a system prompt plus a log of **user lines** and
**replies**. A **fork** is a conversation **cut** from another at a
message: it has a parent and the id of the last message it includes from
that parent. Messages stay on the conversation that wrote them. Nothing is
copied, so a fork's log is the parent's rows up to the cut, then its own.

Every reader of a conversation uses the same **walk**: the log newest
first, crossing to the parent at the cut and keeping only rows at or
before it. The walk reports each row and any digest **anchored** on it.
It decides nothing; the consumer does.

A **digest** is the stored result of one compaction call. It has:

- a **layer**, L1 or L2;
- a **range**, the messages the call read, from `first_id` to the
  **anchor**, which is the last message of the range and the row the
  digest is keyed on;
- a **prior**, the digest the call read as input so its output continues
  it, none on an **opening**;
- its **text**, one JSON object exactly as the compaction model returned
  it.

An L1 digest **folds** the replies in its range. The user lines among
them are not folded: they are short, they are the person's own words, and
they are what the digest was written against. An L2 digest folds L1
digests and the user lines among them, so it folds everything in its
range.

```mermaid
flowchart LR
  subgraph r1["L1 range 1, the opening: 10 replies"]
    direction LR
    u1[u] --> a1[a] --> u2[u] --> a2[a] --> d1[...] --> u10[u] --> a10[a]
  end
  subgraph r2["L1 range 2, a continuation: 5 replies"]
    direction LR
    u11[u] --> a11[a] --> d2[...] --> u15[u] --> a15[a]
  end
  subgraph tail["raw tail: the newest 30 messages, always sent as written"]
    direction LR
    u16[u] --> a16[a] --> d3[...] --> aN[a]
  end
  r1 --> r2 --> tail
  a10 -. anchor .-> D1[("L1 digest 1")]
  a15 -. anchor .-> D2[("L1 digest 2")]
  D1 -- prior --> D2
```

The sizes are the example config's: a raw tail of 30 messages, 10 replies
in the opening L1 range, 5 in each continuation, 10 L1 digests in an L2
range. They live in `config.yaml` under `compaction` and are read on each
use, so a change takes effect on the next call.

## Choosing a range

The **raw tail** is the newest `raw_tail` messages. They are never
compacted and always go as written. A digest anchored inside the tail is
not applied either; it waits until the tail moves past it.

Outside the tail, the next L1 range is found by walking newest first and
collecting rows until the newest row that is done: one that anchors an
applied digest, or one already under a digest anchored in the tail. The
L1 digest anchored there is the prior. The range is then the oldest
`l1_range_replies` replies collected, or `l1_opening_replies` when no
digest exists yet, with the user lines among them. A range that has that
many replies is **ready**. Fewer, and the range is **short** by the
difference. When nothing outside the tail is left, the conversation is
**done** at that layer.

The next L2 range is the same shape one layer up: walk past the tail,
collect until the newest row anchoring an applied L2 digest, which is the
prior. Among the collected rows an L1 anchor counts as a digest, a user
line goes as written, and a reply folded by an L1 digest is passed over.
The range is the oldest `l2_range_digests` digests with the user lines
among them. A raw reply inside an L2 range cannot happen under these
rules; met anyway, nothing is ready, rather than a range with a hole.

```mermaid
flowchart LR
  subgraph l2r["L2 range 1: 10 L1 digests and the user lines among them"]
    direction LR
    D1[("L1 1")] --> D2[("L1 2")] --> dd[...] --> D10[("L1 10")]
  end
  subgraph later["later L1 digests, not yet in an L2 range"]
    direction LR
    D11[("L1 11")] --> D12[("L1 12")]
  end
  l2r --> later
  D10 -. anchor .-> E1[("L2 digest 1")]
```

Ranges never overlap and never leave a gap: each one starts right after
the previous anchor, and each digest's prior is the digest before it at
the same layer. That is what lets a digest be a continuation rather than
a fresh summary.

## One compaction call

Compaction is manual. The compaction page shows what is ready and the
person presses Compact L1 or Compact L2. One call runs at a time per
conversation; a second press while one runs is refused.

```mermaid
flowchart TD
  pick["Choose the next ready range"] --> build["Build the request: prior digest and the range"]
  build --> model["Compaction model, JSON object mode"]
  model --> check{"Shape check"}
  check -- fails --> drop["Nothing stored. The reason is shown."]
  check -- passes --> store[("One row in compactions")]
```

The request is two messages: the system prompt from `prompts/_compact_L1.md`
or `prompts/_compact_L2.md`, and one user message holding a JSON object.
For L1 that object has `previous_record`, the prior's text as an object,
absent on an opening, and `exchanges`, the range's rows in order with
role and content. For L2 it has `previous_l2` and `span`, where a user
line is `{"role": "user", "content": ...}` and an L1 digest is
`{"role": "assistant", "record": {...}}`. Those key names are the prompt
files' contract and keep their names even where the glossary has moved
on. The model is asked for a JSON object through `response_format`.

The reply is checked for shape and nothing else. An L1 digest must have
`present` and `changed` as arrays of strings, and `where` and `clock` as
strings. An L2 digest must have `present`, `characters`, `locations`,
`changed` and `residue` as arrays of strings, and `where` as a string. A
reply that fails is not repaired or stored; the page shows the reason and
nothing changed. A reply that passes is stored exactly as returned.

The stored row records the layer, the range, the prior, the text, the
model asked for and the model that answered, the prompt and completion
token counts, how long the call took, and which conversation's button was
pressed. The compaction prompt's text is stored too, once per distinct
version, and the row points at the version in force. The model call runs
outside the write transaction, so a failed call leaves nothing behind.

What the compaction prompts tell the model to keep and to drop is the
operator's business. The prompt files are private, and this document
does not describe them.

## What a turn sends

**Gather** builds the request for one new turn. It walks the conversation
newest first and keeps, in order:

1. The system prompt, the copy stored on the conversation row.
2. The folded past, oldest first. Past the raw tail, an L2 digest's text
   stands as one assistant message for everything back to its
   `first_id`. An L1 digest's text stands for the replies back to its
   `first_id`, and the user lines among them go as written. Any other row
   goes as written.
3. The raw tail, as written, anchors among it ignored.
4. The **tweak**, when the conversation has one: a second system line
   after the log.
5. A note to the chat model, when any assistant message in the list is a
   JSON object, saying those are stored records of earlier turns and the
   reply is prose.
6. The new user line.

The new user line is appended after the tail is counted, so it never
pushes a stored message out of the tail. Regenerate and edit build the
request as it stood before an earlier user line by dropping that row and
everything newer before the tail is counted.

A digest is applied only when both ends of its range belong to the
conversation being gathered. On a fork that means `first_id` and the
anchor are both at or before the cut, or both on the fork itself. A
range that straddles the cut applies on the parent and not on the fork.
Both sides of a fork start from the same last applicable digest and cut
ranges of the same sizes, so a digest made on either side has the same
range as one the other side would make, and applied digests never
overlap. Which conversation's button made a digest is recorded but
never used to decide where it applies.

## Measuring it

The compaction page is where the person sees the state and decides.
Its numbers come from one pass over the walk, oldest first, sorting rows
into what the next request would send. Token figures are characters
divided by 4 unless the latest reply's prompt count gives an observed
figure for this conversation.

- **Next send** is the size of the request gather would build now, shown
  against the chat model's **threshold**, `compact_threshold` on the
  model in `config.yaml`. The threshold is a guide line, not a trigger:
  the conversation page shows a hint when the last reply's prompt count
  has reached it and a range is ready.
- The **budget** bars show the next send as it is, then as it would be
  after the ready L1 ranges, then after the ready L2 ranges. The L1
  forecast uses the **recent ratio**: digest characters over folded
  characters over the newest 20 L1 digests, since the lifetime ratio
  drifts as the compaction prompt is tuned.
- The **health** chart has one column per applied L1 digest, oldest on
  the left, then one per ready range and one for the raw tail. The
  first row is each digest's size as a share of the replies it folded;
  the second is its **repeated** share. The strip below gives its state:
  folded into an L2 digest, ready for L2, L1 only, a ready range, the
  tail. A column links to the digest's review.
- The **review** shows one digest beside its prior and the range it
  read, field by field. An item in a list that is identical to one in
  the prior's list of the same name is **carried over** and greyed. The
  facts row gives folded and digest sizes, the digest's share, the
  repeated share, and the tokens saved.

**Repeated** is the share of a digest's distinct five-word phrases that
also occur in its prior's text, over every string in the JSON,
lowercased, computed when the page loads. Two flags mark a digest that
did not earn its call: a size at or above 90% of what it folded saved
nothing, and a repeated share at or above 60% mostly copied the prior
forward. Both levels are starting values in `chatter/review.py`.

## Storage

The `compactions` table predates the glossary. Its columns `level`,
`last_id` and `body` are the digest's layer, anchor and text. Only three
places read or write those names: the function that turns a row into a
digest, the store step of a call, and one test helper. A migration will
rename them; until then the schema comments in `schema.sql` say the same
things this document does.

## Next

Three pieces are designed and not yet built: Retry and Undo on the
newest digest, guarded by the prior reference so nothing that has been
continued can be removed; a chart of the prompt count per reply with the
compactions marked on it; and a command-line utility that drives the
same compactor over a whole conversation.

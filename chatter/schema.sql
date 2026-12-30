/* Chatter — SQLite schema.
   Apply once, on a new file: conn.executescript(schema.sql)
   Every connection: PRAGMA foreign_keys = ON

   prompt_text is a copy of the chosen prompt file, taken when the
   conversation is created. Later edits to that file do not change it.
   That text is the system message on every turn of this conversation.
   tweak is a second system line sent after it, editable at any time,
   null when there is none. A fork keeps the tweak when it keeps the
   prompt text; a fork onto a new prompt starts with none, on the
   presumption that the tweak was folded into the new prompt.

   A fork is another row. parent_id is the conversation it was cut from.
   fork_message_id is the last message included from that parent chain.
   Messages stay on the conversation that wrote them. Nothing is copied.
   Deleting a parent does not delete a child.

   prompt_tokens is the prompt count from the completion that wrote an
   assistant reply. User rows leave it empty.

   A digest is one object the compaction model returned, over a range
   of messages. Each row of compactions is a digest; the table and its
   columns keep older names until a later migration renames them: level
   is the digest's layer, last_id is its anchor, body is its text. The
   range is the model's input. For an L1 digest it runs from the user
   lines before the first folded reply through the reply that anchors
   the digest; for an L2 digest, from the row after the prior's anchor
   through this anchor. Gather applies a digest only when first_id and
   the anchor are both in the log it is building, so a range that
   straddles a fork cut applies on one side of the cut and not the
   other. Applied, an L1 digest replaces the assistant replies in its
   range and the user lines still go as written; an L2 digest replaces
   everything in its range. A digest whose anchor is inside the raw
   tail is not applied. Applicable digests never overlap: both sides
   of a fork start from the same last applicable digest and cut the
   same sizes, and a straddler never applies to the other side.

   prior_id is the digest the model read as input, null on an opening.
   prompt_id names the prompt text as it was when the call was made;
   prompt_texts stores each distinct text once. model is what answered,
   from the response; model_requested is the alias from config. run_in
   is the conversation whose button was clicked, kept for display only:
   Gather never filters on it. The unique key is ordered so its index
   also serves a lookup by anchor alone.
*/

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS conversations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    prompt_name TEXT NOT NULL,
    prompt_text TEXT NOT NULL,
    created_at TEXT NOT NULL,
    parent_id INTEGER REFERENCES conversations(id),
    fork_message_id INTEGER,
    tweak TEXT
);

CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    model TEXT,
    created_at TEXT NOT NULL,
    prompt_tokens INTEGER
);

CREATE TABLE IF NOT EXISTS prompt_texts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    text TEXT NOT NULL,
    UNIQUE (name, sha256)
);

CREATE TABLE IF NOT EXISTS compactions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    level INTEGER NOT NULL CHECK (level IN (1, 2)),
    first_id INTEGER NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
    last_id INTEGER NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
    prior_id INTEGER REFERENCES compactions(id),
    body TEXT NOT NULL,
    prompt_id INTEGER REFERENCES prompt_texts(id),
    model_requested TEXT NOT NULL,
    model TEXT,
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    duration_ms INTEGER,
    run_in INTEGER REFERENCES conversations(id) ON DELETE SET NULL,
    created_at TEXT NOT NULL,
    UNIQUE (last_id, level, first_id)
);

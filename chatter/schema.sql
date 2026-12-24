/* Chatter — SQLite schema.
   Apply once, on a new file: conn.executescript(schema.sql)
   Every connection: PRAGMA foreign_keys = ON

   prompt_text is a copy of the chosen prompt file, taken when the
   conversation is created. Later edits to that file do not change it.
   That text is the system message on every turn of this conversation.

   A fork is another row. parent_id is the conversation it was cut from.
   fork_message_id is the last message included from that parent chain.
   Messages stay on the conversation that wrote them. Nothing is copied.
   Deleting a parent does not delete a child.

   compact is the object written for an assistant reply, when a pass has
   run. Empty means the reply is still raw. l2 is the later object that
   replaces a span of those records and the user lines among them. Empty
   means that span has not been folded. prompt_tokens is the prompt count
   from the completion that wrote that reply. User rows leave both empty.
   All three stay on the shared message, so every conversation that
   includes the row can see them. Gather still chooses raw, compact, or
   l2 per conversation.
*/

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS conversations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    prompt_name TEXT NOT NULL,
    prompt_text TEXT NOT NULL,
    created_at TEXT NOT NULL,
    parent_id INTEGER REFERENCES conversations(id),
    fork_message_id INTEGER
);

CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    model TEXT,
    created_at TEXT NOT NULL,
    compact TEXT,
    l2 TEXT,
    prompt_tokens INTEGER
);

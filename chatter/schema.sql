/* Chatter — SQLite schema.
   Apply once, on a new file: conn.executescript(schema.sql)
   Every connection: PRAGMA foreign_keys = ON

   prompt_text is a copy of the chosen prompt file, taken when the
   conversation is created. Later edits to that file do not change it.
   That text is the system message on every turn of this conversation.
*/

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS conversations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    prompt_name TEXT NOT NULL,
    prompt_text TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    model TEXT,
    created_at TEXT NOT NULL
);

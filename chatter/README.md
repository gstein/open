# Chatter

Local chat server. Quart, ezt pages, Bootstrap from the jsDelivr CDN, SQLite, httpx to OpenRouter.

```
cp config.yaml.example config.yaml   # then put the OpenRouter key in
./main.py
```

Listens on **http://127.0.0.1:8765** unless `config.yaml` says otherwise.

`config.yaml` holds the OpenRouter key, the SQLite path (`chats.db` by default, next to `main.py`), and the model dropdown. System prompts are markdown files in `prompts/`. `extraction_model` is the OpenRouter id used to draft one named character. The instructions are read from `prompts/_extract.md` on each request. The draft is shown once and is not stored. The `title` in the file's front matter is the dropdown label. The rest of the file is the system message. A new conversation copies the chosen file. That copy is the system message on every turn. The rest of each request is the conversation's own messages.

The chat log is the SQLite file named in `config.yaml`. Another project can open it. Stop the server first, unless you know the file is not being written.

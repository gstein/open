# Chatter

Local chat server. Quart, ezt pages, Bootstrap from the jsDelivr CDN, SQLite, httpx to OpenRouter.

```
cp config.yaml.example config.yaml   # then put the OpenRouter key in
./main.py
```

Listens on **http://127.0.0.1:8765** unless `config.yaml` says otherwise.

`config.yaml` holds the OpenRouter key, the SQLite path (`chats.db` by default, next to `main.py`), the model dropdown, and the named system prompts. A new conversation copies the chosen prompt. That copy is the system message on every turn of the conversation. The rest of each request is the conversation's own messages.

The chat log is the SQLite file named in `config.yaml`. Another project can open it. Stop the server first, unless you know the file is not being written.

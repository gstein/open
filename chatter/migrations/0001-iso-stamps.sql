-- Rewrite the created_at stamps from 2026-12-29 20:03:11-0600 to the
-- ISO 8601 form now_local() writes, 2026-12-29T20:03:11-06:00, which
-- SQLite's date functions parse. Every stamp before this was 24
-- characters, so the length guards it: a second run changes nothing.
UPDATE messages SET created_at =
  substr(created_at, 1, 10) || 'T' || substr(created_at, 12, 8)
  || substr(created_at, 20, 3) || ':' || substr(created_at, 23, 2)
WHERE length(created_at) = 24;
UPDATE conversations SET created_at =
  substr(created_at, 1, 10) || 'T' || substr(created_at, 12, 8)
  || substr(created_at, 20, 3) || ':' || substr(created_at, 23, 2)
WHERE length(created_at) = 24;

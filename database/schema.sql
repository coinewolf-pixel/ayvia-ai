-- AYVIA own platform: users, bots, sessions, memory, voice settings
-- SQLite-compatible (also works on PostgreSQL with minor types)

CREATE TABLE IF NOT EXISTS users (
  id            TEXT PRIMARY KEY,
  email         TEXT UNIQUE,
  password_hash TEXT,
  display_name  TEXT,
  created_at    REAL NOT NULL,
  is_admin      INTEGER DEFAULT 0
);

CREATE TABLE IF NOT EXISTS bots (
  id            TEXT PRIMARY KEY,
  owner_id      TEXT NOT NULL,
  name          TEXT NOT NULL,
  gender        TEXT DEFAULT 'female',
  style         TEXT,
  voice_id      TEXT DEFAULT 'irina',
  uncensored    INTEGER DEFAULT 1,
  system_extra  TEXT,
  created_at    REAL NOT NULL,
  updated_at    REAL NOT NULL,
  FOREIGN KEY (owner_id) REFERENCES users(id)
);

CREATE TABLE IF NOT EXISTS sessions (
  id            TEXT PRIMARY KEY,
  user_id       TEXT NOT NULL,
  bot_id        TEXT,
  title         TEXT,
  created_at    REAL NOT NULL,
  updated_at    REAL NOT NULL,
  FOREIGN KEY (user_id) REFERENCES users(id)
);

CREATE TABLE IF NOT EXISTS messages (
  id            TEXT PRIMARY KEY,
  session_id    TEXT NOT NULL,
  role          TEXT NOT NULL,
  content       TEXT NOT NULL,
  modality      TEXT DEFAULT 'text', -- text|voice|image
  created_at    REAL NOT NULL,
  FOREIGN KEY (session_id) REFERENCES sessions(id)
);

CREATE TABLE IF NOT EXISTS memory_facts (
  id            TEXT PRIMARY KEY,
  user_id       TEXT NOT NULL,
  bot_id        TEXT,
  key           TEXT NOT NULL,
  value         TEXT NOT NULL,
  created_at    REAL NOT NULL,
  UNIQUE(user_id, bot_id, key)
);

CREATE TABLE IF NOT EXISTS voice_profiles (
  id            TEXT PRIMARY KEY,
  name          TEXT NOT NULL,
  engine        TEXT DEFAULT 'piper', -- piper|ohantts
  voice_key     TEXT NOT NULL,        -- irina|denis|...
  style         TEXT DEFAULT 'normal',
  sample_rate   INTEGER DEFAULT 22050,
  enabled       INTEGER DEFAULT 1
);

CREATE TABLE IF NOT EXISTS api_keys (
  id            TEXT PRIMARY KEY,
  user_id       TEXT NOT NULL,
  key_hash      TEXT NOT NULL,
  name          TEXT,
  created_at    REAL NOT NULL,
  last_used     REAL
);

CREATE TABLE IF NOT EXISTS model_routes (
  id            TEXT PRIMARY KEY,
  name          TEXT NOT NULL,       -- chat|code|vision|nsfw|voice_intent
  provider      TEXT DEFAULT 'ollama',
  model         TEXT NOT NULL,
  priority      INTEGER DEFAULT 100,
  enabled       INTEGER DEFAULT 1
);

INSERT OR IGNORE INTO model_routes (id, name, provider, model, priority) VALUES
 ('r_chat', 'chat', 'ollama', 'qwen2.5:7b-instruct-q4_K_M', 100),
 ('r_code', 'code', 'ollama', 'qwen2.5-coder:7b', 100),
 ('r_vision', 'vision', 'ollama', 'qwen2.5vl:7b', 100),
 ('r_nsfw', 'nsfw', 'ollama', 'dolphin-llama3', 100);

INSERT OR IGNORE INTO voice_profiles (id, name, engine, voice_key, style) VALUES
 ('v_irina', 'Ирина', 'piper', 'irina', 'normal'),
 ('v_denis', 'Денис', 'piper', 'denis', 'serious'),
 ('v_ruslan', 'Руслан', 'piper', 'ruslan', 'cynical');

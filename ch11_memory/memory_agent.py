# file: ch11_memory/memory_agent.py
"""Project 5: a conversational agent with short-term and long-term memory."""
import logging
import sqlite3
import time
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from llm import client, chat, embed, MODEL, CHEAP_MODEL

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("memory")

try:
    import tiktoken
    _enc = tiktoken.get_encoding("o200k_base")
except Exception:  # not installed, or offline on first use
    _enc = None

def count_tokens(text: str) -> int:
    """Exact count with tiktoken, else the ~4-characters-per-token rule."""
    return len(_enc.encode(text)) if _enc else len(text) // 4 + 1

# ---------- 1. Short-term buffer with rolling summary ----------
def summarize(old_summary: str, messages: list[dict]) -> str:
    transcript = "\n".join(f"{m['role']}: {m['content']}" for m in messages)
    prompt = (f"Current summary:\n{old_summary or '(empty)'}\n\n"
              f"New lines of conversation:\n{transcript}\n\n"
              "Write an updated summary in under 120 words. Keep names, "
              "decisions and open questions. Drop small talk.")
    return chat(prompt, model=CHEAP_MODEL)

class ShortTermBuffer:
    def __init__(self, max_turns: int = 6, token_budget: int = 1500):
        self.turns: list[dict] = []   # alternating user / assistant messages
        self.summary = ""             # compressed version of older turns
        self.max_turns, self.token_budget = max_turns, token_budget

    def tokens(self) -> int:
        return count_tokens(self.summary) + sum(
            count_tokens(m["content"]) for m in self.turns)

    def add_turn(self, user: str, assistant: str) -> None:
        self.turns += [{"role": "user", "content": user},
                       {"role": "assistant", "content": assistant}]
        overflow: list[dict] = []
        while len(self.turns) > 2 and (len(self.turns) > 2 * self.max_turns
                                       or self.tokens() > self.token_budget):
            overflow += self.turns[:2]          # oldest user+assistant pair
            self.turns = self.turns[2:]
        if overflow:
            log.info("compressing %d old messages into summary", len(overflow))
            self.summary = summarize(self.summary, overflow)

# ---------- 2. Memory extraction with structured output ----------
class Memory(BaseModel):
    text: str = Field(description="One self-contained fact about the user")
    kind: Literal["fact", "preference", "event"]
    importance: int = Field(description="1 = trivia ... 5 = critical")

class Extraction(BaseModel):
    memories: list[Memory]

def extract_memories(user: str, assistant: str) -> list[Memory]:
    completion = client.chat.completions.parse(
        model=CHEAP_MODEL,
        messages=[
            {"role": "system", "content": (
                "Extract durable facts about the USER worth remembering in "
                "future conversations (identity, preferences, plans, "
                "constraints). Write each as a short third-person sentence. "
                "Ignore questions and chit-chat. Return an empty list if none.")},
            {"role": "user", "content": f"User: {user}\nAssistant: {assistant}"},
        ],
        response_format=Extraction)
    parsed = completion.choices[0].message.parsed
    return [m for m in parsed.memories if m.importance >= 2] if parsed else []

# ---------- 3. Long-term vector store in SQLite ----------
class MemoryStore:
    def __init__(self, path: str = "memories.db"):
        self.db = sqlite3.connect(path)
        self.db.execute("""CREATE TABLE IF NOT EXISTS memories (
            id INTEGER PRIMARY KEY, user_id TEXT, text TEXT, kind TEXT,
            importance INTEGER, created REAL, vec BLOB)""")

    def _rows(self, user_id: str) -> list[tuple]:
        return self.db.execute("SELECT id, text, created, vec FROM memories "
                               "WHERE user_id = ?", (user_id,)).fetchall()

    def _rank(self, rows, q, k: int, min_sim: float, half_life: float = 30):
        mat = np.stack([np.frombuffer(r[3], dtype=np.float32) for r in rows])
        sims = mat @ q / (np.linalg.norm(mat, axis=1) * np.linalg.norm(q))
        age_days = (time.time() - np.array([r[2] for r in rows])) / 86400
        recency = 0.5 ** (age_days / half_life)   # 1.0 today, halves per 30d
        scores = 0.8 * sims + 0.2 * recency
        keep = [i for i in np.argsort(-scores) if sims[i] >= min_sim][:k]
        return [(rows[i][0], rows[i][1], float(scores[i])) for i in keep]

    def search(self, user_id: str, query: str, k=4, min_sim=0.30):
        rows = self._rows(user_id)
        if not rows:
            return []
        q = np.array(embed([query])[0], dtype=np.float32)
        return self._rank(rows, q, k, min_sim)

    def add(self, user_id: str, m: Memory) -> None:
        vec = np.array(embed([m.text])[0], dtype=np.float32)
        rows = self._rows(user_id)
        if rows and self._rank(rows, vec, 1, 0.90):  # near-duplicate: skip
            return
        self.db.execute("INSERT INTO memories (user_id, text, kind, importance,"
                        " created, vec) VALUES (?, ?, ?, ?, ?, ?)",
                        (user_id, m.text, m.kind, m.importance, time.time(),
                         vec.tobytes()))
        self.db.commit()
        log.info("stored memory: %s", m.text)

    def forget(self, user_id: str, about: str) -> list[str]:
        hits = self.search(user_id, about, k=10, min_sim=0.45)
        self.db.executemany("DELETE FROM memories WHERE id = ?",
                            [(h[0],) for h in hits])
        self.db.commit()
        return [h[1] for h in hits]

# ---------- 4. The agent: retrieve, answer, remember, compress ----------
SYSTEM = "You are a friendly personal assistant. Be concise."

class MemoryAgent:
    def __init__(self, user_id: str, store: MemoryStore, **buffer_kw):
        self.user_id, self.store = user_id, store
        self.buffer = ShortTermBuffer(**buffer_kw)

    def respond(self, user_text: str) -> str:
        system = SYSTEM
        if self.buffer.summary:
            system += f"\n\nEarlier in this conversation:\n{self.buffer.summary}"
        hits = self.store.search(self.user_id, user_text)
        if hits:
            facts = "\n".join(f"- {text}" for _, text, _ in hits)
            system += f"\n\nWhat you remember about the user:\n{facts}"
        messages = [{"role": "system", "content": system}, *self.buffer.turns,
                    {"role": "user", "content": user_text}]
        reply = chat(messages, model=MODEL)
        for m in extract_memories(user_text, reply):
            self.store.add(self.user_id, m)
        self.buffer.add_turn(user_text, reply)
        return reply

if __name__ == "__main__":
    store = MemoryStore()
    agent = MemoryAgent("asha", store, max_turns=2, token_budget=400)
    for msg in ["Hi! I'm Asha, a backend developer in Pune. I'm vegetarian.",
                "My sister and I are going to Tokyo from 12 to 18 March.",
                "Suggest one dinner idea for our first night."]:
        print(f"\nUSER: {msg}\nBOT:  {agent.respond(msg)}")
    print("\n--- new session: empty buffer, same long-term store ---")
    agent = MemoryAgent("asha", store)
    print("BOT: ", agent.respond("Remind me, when is my trip and with whom?"))
    while (text := input("\nyou> ").strip()) not in ("", "/quit"):
        if text.startswith("/forget "):
            print("Deleted:", store.forget("asha", text[8:]))
        else:
            print("BOT: ", agent.respond(text))

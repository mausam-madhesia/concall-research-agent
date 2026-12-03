"""Thin, provider-agnostic LLM clients (Gemini REST + Groq OpenAI-compatible REST).

Why hand-written instead of a framework: every call is logged (tokens, latency,
list-price cost) so the README can report cost and time per note honestly, and
swapping the model is a one-line config change.
"""
from __future__ import annotations

import json
import os
import random
import time
from dataclasses import dataclass, field
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]

# Paid list prices in USD per 1M tokens (we run on free tiers, so actual spend is 0;
# these show what the same workload would cost in production).
# Sources (checked 3 Dec 2026): ai.google.dev/pricing ; Groq model docs (gpt-oss-120b $0.15/$0.60).
PRICES = {
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.1-flash-lite": (0.25, 1.50),
    "gemini-3.8-flash": (0.75, 3.75),
    "gemma-4-31b-it": (0.0, 0.0),  # no paid tier listed
    "openai/gpt-oss-120b": (0.15, 0.60),
}


def load_env():
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


@dataclass
class Usage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0
    cost_usd: float = 0.0
    log: list = field(default_factory=list)

    def add(self, model, inp, out, secs):
        pin, pout = PRICES.get(model, (0, 0))
        c = inp / 1e6 * pin + out / 1e6 * pout
        self.calls += 1
        self.input_tokens += inp
        self.output_tokens += out
        self.seconds += secs
        self.cost_usd += c
        self.log.append({"model": model, "in": inp, "out": out, "sec": round(secs, 2), "usd": round(c, 6)})

    def summary(self):
        return {"calls": self.calls, "input_tokens": self.input_tokens, "output_tokens": self.output_tokens,
                "llm_seconds": round(self.seconds, 1), "list_price_usd": round(self.cost_usd, 5)}


def _post_with_retry(url, headers, body, max_tries=8, timeout=180):
    """Free tiers throw 429 (rate limit) and 503 (high demand). Back off and retry."""
    for attempt in range(max_tries):
        try:
            r = requests.post(url, headers=headers, json=body, timeout=timeout)
        except requests.RequestException as e:
            wait = min(60, 2 ** attempt) + random.random()
            print(f"    network error {type(e).__name__}, retry in {wait:.0f}s")
            time.sleep(wait)
            continue
        if r.status_code == 200:
            return r.json()
        if r.status_code == 429 and ("per day" in r.text or "TPD" in r.text or "RPD" in r.text):
            raise RuntimeError("DAILY_QUOTA_EXHAUSTED: " + r.text[:300])  # retrying won't help until it resets
        if r.status_code in (429, 500, 502, 503, 504):
            wait = min(90, 5 * 2 ** attempt) + random.random() * 3
            print(f"    HTTP {r.status_code}, retry in {wait:.0f}s :: {r.text[:200]}")
            time.sleep(wait)
            continue
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:500]}")
    raise RuntimeError("gave up after retries")


class Gemini:
    """Gemini generateContent with function calling and JSON-schema output."""

    def __init__(self, model: str, usage: Usage):
        load_env()
        self.model, self.usage = model, usage
        self.key = os.environ["GEMINI_API_KEY"]

    def generate(self, contents, system=None, tools=None, response_schema=None, temperature=0.0):
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        body = {"contents": contents, "generationConfig": {"temperature": temperature}}
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        if tools:
            body["tools"] = [{"functionDeclarations": tools}]
        if response_schema:
            body["generationConfig"]["responseMimeType"] = "application/json"
            body["generationConfig"]["responseSchema"] = response_schema
        t0 = time.time()
        data = _post_with_retry(url, {"x-goog-api-key": self.key, "Content-Type": "application/json"}, body)
        meta = data.get("usageMetadata", {})
        out = meta.get("candidatesTokenCount", 0) + meta.get("thoughtsTokenCount", 0)
        self.usage.add(self.model, meta.get("promptTokenCount", 0), out, time.time() - t0)
        cand = (data.get("candidates") or [{}])[0]
        return cand.get("content", {"role": "model", "parts": []}), cand.get("finishReason")


class Groq:
    """OpenAI-compatible chat completions on Groq (used for the judge)."""

    def __init__(self, model: str, usage: Usage):
        load_env()
        self.model, self.usage = model, usage
        self.key = os.environ["GROQ_API_KEY"]

    def chat(self, messages, json_mode=True, temperature=0.0, max_tokens=4000):
        body = {"model": self.model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
        if "gpt-oss" in self.model:
            body["reasoning_effort"] = "low"  # keeps judge tokens (and free-tier quota) small
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        t0 = time.time()
        data = _post_with_retry("https://api.groq.com/openai/v1/chat/completions",
                                {"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"}, body)
        u = data.get("usage", {})
        self.usage.add(self.model, u.get("prompt_tokens", 0), u.get("completion_tokens", 0), time.time() - t0)
        return data["choices"][0]["message"]["content"]

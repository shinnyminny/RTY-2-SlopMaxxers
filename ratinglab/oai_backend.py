"""Alternative model transport: any OpenAI-compatible chat API (default: Groq).

The harness (tools, memory, budgets, fairness gate, claim checker, locked
holdout) is identical; this only translates our tool-use loop to the
OpenAI "chat.completions + tools" wire format and back.

Env:
  GROQ_API_KEY         key (or OAI_API_KEY for another provider)
  OAI_BASE_URL         default https://api.groq.com/openai/v1
  OAI_MODEL            model id (list them: python -m ratinglab models)
  OAI_PRICE_IN/OUT     $ per million tokens, for the dollar cap. Set these from
                       the provider's pricing page; the defaults are a
                       deliberately HIGH assumption so the cap errs on the safe side.
"""
import json
import os
import time
from types import SimpleNamespace as NS

import httpx

DEFAULT_URL = "https://api.groq.com/openai/v1"


def _key():
    k = os.environ.get("GROQ_API_KEY") or os.environ.get("OAI_API_KEY")
    if not k:
        raise SystemExit("No GROQ_API_KEY (or OAI_API_KEY) in .env.")
    return k


def list_models():
    base = os.environ.get("OAI_BASE_URL", DEFAULT_URL)
    r = httpx.get(f"{base}/models", headers={"Authorization": f"Bearer {_key()}"}, timeout=30)
    r.raise_for_status()
    return sorted(m["id"] for m in r.json().get("data", []))


def to_openai(system, tools, messages):
    out = [{"role": "system", "content": system}]
    for m in messages:
        c = m["content"]
        if isinstance(c, str):
            out.append({"role": m["role"], "content": c})
            continue
        if m["role"] == "assistant":
            text = " ".join(b.text for b in c if getattr(b, "type", "") == "text" and b.text)
            calls = [{"id": b.id, "type": "function",
                      "function": {"name": b.name, "arguments": json.dumps(b.input)}}
                     for b in c if getattr(b, "type", "") == "tool_use"]
            msg = {"role": "assistant", "content": text or None}
            if calls:
                msg["tool_calls"] = calls
            out.append(msg)
            continue
        extra = []
        for b in c:
            if isinstance(b, dict) and b.get("type") == "tool_result":
                out.append({"role": "tool", "tool_call_id": b["tool_use_id"], "content": b["content"]})
            elif isinstance(b, dict) and b.get("type") == "text":
                extra.append(b["text"])
        if extra:
            out.append({"role": "user", "content": "\n".join(extra)})
    out = compact(out)
    fns = [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                              "parameters": t["input_schema"]}} for t in tools]
    return out, fns


def _est(msgs):
    return sum(len(json.dumps(m)) for m in msgs) // 4


def compact(msgs, limit=None):
    """Context compaction: the lab notebook is the agent's long-term memory, so once the
    transcript gets too big for the provider's per-request limit, older tool results and
    older assistant text are replaced by short pointers (oldest first). The last 4
    messages always stay intact."""
    limit = limit or int(os.environ.get("OAI_MAX_PROMPT_TOKENS", 4200))
    keep_from = max(1, len(msgs) - 4)
    for i in range(1, keep_from):
        if _est(msgs) <= limit:
            break
        m = msgs[i]
        if m["role"] == "tool" and len(m["content"]) > 160:
            m["content"] = m["content"][:120] + " ... [older result compacted; full record in read_notebook]"
        elif m["role"] == "assistant" and m.get("content") and len(m["content"]) > 200:
            m["content"] = m["content"][:160] + " ..."
        elif m["role"] == "user" and i > 1 and len(m.get("content") or "") > 200:
            m["content"] = m["content"][:160] + " ..."
    return msgs


class OpenAICompatClient:
    def __init__(self, model=None, base_url=None):
        self.base = base_url or os.environ.get("OAI_BASE_URL", DEFAULT_URL)
        self.model = model or os.environ.get("OAI_MODEL")
        if not self.model:
            raise SystemExit("Set OAI_MODEL in .env (see `python -m ratinglab models`).")
        self.price = {"input": float(os.environ.get("OAI_PRICE_IN", 3.0)),
                      "output": float(os.environ.get("OAI_PRICE_OUT", 15.0)), "cache_read": 0.0, "cache_write": 0.0}
        self.http = httpx.Client(timeout=300, headers={"Authorization": f"Bearer {_key()}"})
        self.beta = NS(messages=NS(create=self._create))

    def _post(self, body):
        for attempt in range(10):
            r = self.http.post(f"{self.base}/chat/completions", json=body)
            if r.status_code == 400 and "tool_use_failed" in r.text:
                # the model emitted a malformed tool call; ask again (sampling differs each time)
                time.sleep(2)
                continue
            if r.status_code == 429 or r.status_code >= 500:
                wait = float(r.headers.get("retry-after", 2 ** attempt))
                time.sleep(min(wait, 30))
                continue
            if r.status_code >= 400:
                raise RuntimeError(f"{r.status_code} from model API: {r.text[:400]}")
            return r.json()
        raise RuntimeError(f"model API kept failing ({r.status_code}): {r.text[:200]}")

    def _create(self, system, tools, messages, max_tokens=8000, **_):
        msgs, fns = to_openai(system, tools, messages)
        data = self._post({"model": self.model, "messages": msgs, "tools": fns, "tool_choice": "auto",
                           "max_tokens": int(os.environ.get("OAI_MAX_TOKENS", 3000)), "temperature": 0.3})
        ch = data["choices"][0]
        msg = ch["message"]
        content = []
        if msg.get("content"):
            content.append(NS(type="text", text=msg["content"]))
        for tc in msg.get("tool_calls") or []:
            try:
                args = json.loads(tc["function"]["arguments"] or "{}")
            except json.JSONDecodeError:
                args = {"_invalid_json": tc["function"]["arguments"][:500]}
            content.append(NS(type="tool_use", id=tc["id"], name=tc["function"]["name"], input=args))
        stop = "tool_use" if msg.get("tool_calls") else ("max_tokens" if ch.get("finish_reason") == "length" else "end_turn")
        u = data.get("usage", {})
        usage = NS(input_tokens=u.get("prompt_tokens", 0), output_tokens=u.get("completion_tokens", 0),
                   cache_read_input_tokens=0, cache_creation_input_tokens=0)
        return NS(content=content, stop_reason=stop, usage=usage, model=data.get("model", self.model))

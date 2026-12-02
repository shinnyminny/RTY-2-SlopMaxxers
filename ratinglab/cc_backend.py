"""Alternative model transport: the local Claude Code CLI (`claude -p`) instead of the API.

For teams without an API key: each turn, the conversation so far is rendered
as text and sent to `claude -p` with all built-in tools DISABLED, so the model
can act only through our harness's tools. The response is structured JSON
(one optional tool call per turn). The harness, budgets and guardrails are
identical; only the transport differs. Cost is billed to the user's Claude
plan, so the dollar cap here counts the CLI's reported cost.
"""
import json
import subprocess
from types import SimpleNamespace as NS

SCHEMA = {
    "type": "object",
    "properties": {
        "say": {"type": "string", "description": "Short note to the human: your reasoning or hypothesis."},
        "tool": {"type": "string", "enum": ["read_notebook", "diagnose", "run_experiment", "submit_final", "none"]},
        "input": {"type": "object", "description": "Arguments for the tool, as its schema describes."},
    },
    "required": ["say", "tool", "input"],
}


def _render(messages):
    out = []
    for m in messages:
        c = m["content"]
        if isinstance(c, str):
            out.append(f"[{m['role']}] {c}")
            continue
        for b in c:
            if isinstance(b, dict):
                if b.get("type") == "tool_result":
                    out.append(f"[tool result] {b['content']}")
                elif b.get("type") == "text":
                    out.append(f"[{m['role']}] {b['text']}")
            elif getattr(b, "type", "") == "text":
                out.append(f"[you said] {b.text}")
            elif getattr(b, "type", "") == "tool_use":
                out.append(f"[you called] {b.name} {json.dumps(b.input)}")
    return "\n\n".join(out)


class ClaudeCodeClient:
    def __init__(self, model="claude-opus-5-5", timeout=600):
        self.model, self.timeout, self.n = model, timeout, 0
        self.beta = NS(messages=NS(create=self._create))

    def _create(self, model, system, tools, messages, **_):
        tool_doc = "\n".join(f"- {t['name']}: {t['description']} Input schema: {json.dumps(t['input_schema'])}"
                             for t in tools)
        sys_prompt = (system + "\n\nYou act ONLY through these tools, one call per turn:\n" + tool_doc +
                      "\n\nReply with JSON: say (one or two sentences), tool (a tool name, or 'none'), input.")
        prompt = "Conversation so far:\n\n" + _render(messages) + "\n\nYour next step?"
        cmd = ["claude", "-p", "--model", self.model, "--tools", "", "--no-session-persistence",
               "--output-format", "json", "--json-schema", json.dumps(SCHEMA), "--system-prompt", sys_prompt]
        p = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=self.timeout)
        try:
            res = json.loads(p.stdout)
        except json.JSONDecodeError:
            raise RuntimeError(f"claude CLI failed: {p.stderr[:300] or p.stdout[:300]}")
        if res.get("is_error"):
            raise RuntimeError(f"claude CLI error: {res.get('result')}")
        data = res.get("structured_output")
        if data is None:
            txt = res.get("result", "").strip().strip("`")
            txt = txt[txt.find("{"):txt.rfind("}") + 1]
            data = json.loads(txt)
        self.n += 1
        content = [NS(type="text", text=data.get("say", ""))]
        stop = "end_turn"
        if data.get("tool") and data["tool"] != "none":
            content.append(NS(type="tool_use", id=f"cc{self.n}", name=data["tool"], input=data.get("input") or {}))
            stop = "tool_use"
        u = res.get("usage", {})
        usage = NS(input_tokens=u.get("input_tokens", 0), output_tokens=u.get("output_tokens", 0),
                   cache_read_input_tokens=u.get("cache_read_input_tokens", 0),
                   cache_creation_input_tokens=u.get("cache_creation_input_tokens", 0))
        return NS(content=content, stop_reason=stop, usage=usage)

"""Language model calls. The app only ever uses the local models; 'claude' exists for scoring public test data."""
import json
import os
import shutil
import subprocess
import tempfile
import time
from functools import lru_cache
from pathlib import Path

LOCAL = "qwen3.5:4b"
EMBED = "qwen3-embedding:0.6b"
HOST = "http://127.0.0.1:11434"
CTX = 8192


@lru_cache
def chat(model):
    from langchain_ollama import ChatOllama
    return ChatOllama(model=model, base_url=HOST, temperature=0, seed=1, num_ctx=CTX, num_predict=1500, keep_alive="30m",
                      **({"reasoning": False} if model.startswith("qwen3") else {}))


def structured(system, user, schema, model=LOCAL):
    """Ask for an answer that fits a pydantic schema."""
    if model.startswith("claude"):
        out, _ = ask_claude(system, user, strict(schema.model_json_schema()), model)
        for k, p in schema.model_json_schema()["properties"].items():  # the hosted API cannot be told a list limit, so cut long lists here
            if p.get("maxItems") and isinstance(out.get(k), list):
                out[k] = out[k][:p["maxItems"]]
        return schema.model_validate(out)
    runner = chat(model).with_structured_output(schema, method="json_schema", include_raw=True)
    for attempt in range(2):
        r = runner.invoke([("system", system), ("human", user + ("\n\nKeep the answer short." if attempt else ""))])
        if r["parsed"] is not None:
            return r["parsed"]
    raise ValueError(f"The model did not return a usable answer: {str(r['raw'].content)[-200:]}")


@lru_cache
def embedder():
    from langchain_ollama import OllamaEmbeddings
    return OllamaEmbeddings(model=EMBED, base_url=HOST, keep_alive=1800)


def embed_documents(texts):
    for attempt in range(4):
        try:
            return embedder().embed_documents(texts)
        except Exception:  # noqa: BLE001  the local server sometimes restarts a model when memory is tight
            if attempt == 3:
                raise
            time.sleep(5 * (attempt + 1))


def embed_query(text):
    return embedder().embed_query("Instruct: Given a question about a policy, contract or law, retrieve the clauses that answer it\nQuery: " + text)


def fill_vectors(store, batch=64, progress=None):
    todo = store.missing_vectors()
    todo.sort(key=lambda x: len(x[1]))
    for i in range(0, len(todo), batch):
        part = todo[i:i + batch]
        store.save_vectors(list(zip([h for h, _ in part], embed_documents([t[:6000] for _, t in part]))))
        if progress:
            progress(min(1.0, (i + batch) / len(todo)))
    return len(todo)


# Hosted model, for evaluation on public data only

def strict(s):
    if isinstance(s, dict):
        s = {k: strict(v) for k, v in s.items() if k != "maxItems"}
        if s.get("type") == "object":
            s["additionalProperties"] = False
    return [strict(x) for x in s] if isinstance(s, list) else s


def find_claude():
    if os.environ.get("CLAUDE_EXE") or shutil.which("claude"):
        return os.environ.get("CLAUDE_EXE") or shutil.which("claude")
    hits = sorted((Path.home() / ".vscode" / "extensions").glob("anthropic.claude-code-*/resources/native-binary/claude*"), key=lambda p: p.stat().st_mtime)
    if not hits:
        raise RuntimeError("Claude Code not found. Install it, or set CLAUDE_EXE.")
    return str(hits[-1])


def ask_claude(system, prompt, schema, model, effort="low"):
    """One independent call through the signed-in Claude plan: no tools, no files, no API key."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("ANTHROPIC_", "CLAUDE"))}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as empty:
        sysfile = Path(empty) / "system.md"
        sysfile.write_text(system, encoding="utf-8")
        cmd = [find_claude(), "-p", "--model", model, "--effort", effort, "--tools", "", "--strict-mcp-config", "--setting-sources", "",
               "--no-session-persistence", "--system-prompt-file", str(sysfile), "--json-schema", json.dumps(schema), "--output-format", "json"]
        p = subprocess.run(cmd, input=prompt, capture_output=True, text=True, encoding="utf-8", cwd=empty, env=env, timeout=300)
    try:
        d = json.loads(p.stdout)
    except json.JSONDecodeError:
        raise RuntimeError(f"No JSON from Claude: {(p.stdout or p.stderr)[-300:]}") from None
    if d.get("is_error") or not d.get("structured_output"):
        raise RuntimeError(f"Claude call failed: {str(d.get('result'))[:300]}")
    return d["structured_output"], {"usd": d.get("total_cost_usd", 0), "seconds": d.get("duration_ms", 0) / 1000}

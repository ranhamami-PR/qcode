"""Talk to a model: stream a chat with tool calling from Ollama's native API or from any OpenAI-compatible API.

stream_chat() yields events:
  ("text", str)        a piece of the answer
  ("thinking", str)    a piece of the model's reasoning (only some models)
  ("usage", {"prompt": n, "completion": n})
  ("tool_calls", [{"id", "name", "arguments": dict | None, "raw": str}])   once, at the end, if the model wants tools
Messages use the OpenAI shape; assistant tool_calls carry "arguments" as a JSON string.
"""
import json
import socket
import urllib.error
import urllib.request
import uuid
from pathlib import Path

from . import images as imgmod

USER_AGENT = "qcode/0.1"


class LLMError(Exception):
    def __init__(self, msg, status=None, detail=""):
        super().__init__(msg)
        self.status = status
        self.detail = detail


def _post(url, body, headers=None, timeout=900):
    req = urllib.request.Request(url, json.dumps(body).encode(),
                                 dict({"Content-Type": "application/json", "User-Agent": USER_AGENT}, **(headers or {})))
    try:
        return urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        try:
            detail = e.read().decode("utf-8", "replace")[:600]
        except Exception:
            detail = ""
        finally:
            e.close()
        raise LLMError("HTTP %d from %s: %s" % (e.code, url, detail), e.code, detail) from None
    except urllib.error.URLError as e:
        raise LLMError("cannot reach %s: %s" % (url, e.reason)) from None
    except (socket.timeout, TimeoutError):
        raise LLMError("timed out waiting for %s" % url) from None


def _tool_specs(tools):
    return [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                              "parameters": t["parameters"]}} for t in tools]


def _call(cid, name, args):
    """Normalise one tool call: arguments is a dict, or None when the model sent text that is not valid JSON."""
    raw = ""
    if isinstance(args, str):
        raw = args
        try:
            args = json.loads(args) if args.strip() else {}
        except ValueError:
            args = None
    elif args is None:
        args = {}
    if isinstance(args, dict) and not raw:
        raw = json.dumps(args, ensure_ascii=False)
    if args is not None and not isinstance(args, dict):
        args = None
    return {"id": cid or "call_" + uuid.uuid4().hex[:8], "name": name or "", "arguments": args, "raw": raw}


_vision_cache = {}


def vision_support(mcfg, api_key=None):
    """Can this model see images? True / False, or None when it cannot be found out. The config key vision = true|false decides if present;
    for Ollama the model's capabilities are asked once (/api/show)."""
    if "vision" in mcfg:
        return bool(mcfg["vision"])
    if mcfg["provider"] != "ollama":
        return None
    key = (mcfg["base_url"], mcfg["model"])
    if key not in _vision_cache:
        try:
            with _post(mcfg["base_url"].rstrip("/") + "/api/show", {"model": mcfg["model"]},
                       {"Authorization": "Bearer " + api_key} if api_key else {}, timeout=20) as r:
                caps = json.loads(r.read().decode("utf-8", "replace")).get("capabilities")
            _vision_cache[key] = ("vision" in caps) if isinstance(caps, list) else None
        except (LLMError, ValueError, OSError):
            _vision_cache[key] = None
    return _vision_cache[key]


def _image_parts(messages, vision):
    """For every user message with images: ([(base64, mime)], note text). Only the most recent ones are sent."""
    plan, out = imgmod.split_for_request(messages), {}
    for i, paths in plan.items():
        m, got, note = messages[i], [], ""
        if paths is None:
            note = imgmod.old_note(m)
        elif not vision:
            note = "\n[%d image%s attached, but this model cannot see images: %s]" % (len(paths), "" if len(paths) == 1 else "s", ", ".join(Path(p).name for p in paths))
        else:
            for p in paths:
                try:
                    got.append(imgmod.encode(p))
                except imgmod.ImageError as e:
                    note += "\n[image not sent: %s]" % e
        out[i] = (got, note)
    return out


# ------------------------------------------------------------------ Ollama (native)
def _to_ollama_messages(messages, vision=True):
    out = []
    pics = _image_parts(messages, vision)
    for idx, m in enumerate(messages):
        if idx in pics:
            got, note = pics[idx]
            msg = {"role": m["role"], "content": (m.get("content") or "") + note}
            if got:
                msg["images"] = [b for b, _ in got]
            out.append(msg)
            continue
        if m["role"] == "assistant" and m.get("tool_calls"):
            calls = []
            for tc in m["tool_calls"]:
                f = tc["function"]
                args = f["arguments"]
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except ValueError:
                        args = {}
                calls.append({"function": {"name": f["name"], "arguments": args}})
            out.append({"role": "assistant", "content": m.get("content") or "", "tool_calls": calls})
        elif m["role"] == "tool":
            out.append({"role": "tool", "content": m.get("content") or "", "tool_name": m.get("name", "")})
        else:
            out.append({"role": m["role"], "content": m.get("content") or ""})
    return out


def _sees(mcfg, messages, api_key):
    """Only look the capability up when a message actually carries images (no extra request otherwise)."""
    return any(m.get("images") for m in messages) and vision_support(mcfg, api_key) is not False


def _ollama(mcfg, messages, tools, api_key):
    base = mcfg["base_url"].rstrip("/")
    body = {"model": mcfg["model"], "messages": _to_ollama_messages(messages, _sees(mcfg, messages, api_key)), "stream": True,
            "options": {"num_ctx": int(mcfg.get("context_tokens", 16384))},
            "keep_alive": mcfg.get("keep_alive", "30m")}
    if "temperature" in mcfg:
        body["options"]["temperature"] = mcfg["temperature"]
    if tools:
        body["tools"] = _tool_specs(tools)
    if "think" in mcfg:
        body["think"] = mcfg["think"]
    headers = {"Authorization": "Bearer " + api_key} if api_key else {}
    try:
        resp = _post(base + "/api/chat", body, headers)
    except LLMError as e:
        if e.status == 400 and "think" in body and "think" in e.detail.lower():
            body.pop("think")  # this model does not support the think option
            resp = _post(base + "/api/chat", body, headers)
        else:
            raise
    calls = []
    with resp:
        for raw in resp:
            line = raw.strip()
            if not line:
                continue
            d = json.loads(line)
            if d.get("error"):
                raise LLMError(str(d["error"]))
            m = d.get("message") or {}
            if m.get("thinking"):
                yield ("thinking", m["thinking"])
            if m.get("content"):
                yield ("text", m["content"])
            for tc in m.get("tool_calls") or []:
                f = tc.get("function") or {}
                calls.append(_call(tc.get("id"), f.get("name"), f.get("arguments")))
            if d.get("done"):
                yield ("usage", {"prompt": d.get("prompt_eval_count", 0), "completion": d.get("eval_count", 0)})
    if calls:
        yield ("tool_calls", calls)


# ------------------------------------------------------------------ OpenAI-compatible
def _to_openai_messages(messages, vision=True):
    out = []
    pics = _image_parts(messages, vision)
    for idx, m in enumerate(messages):
        if idx in pics:
            got, note = pics[idx]
            text = (m.get("content") or "") + note
            out.append({"role": m["role"], "content": ([{"type": "text", "text": text}] + [
                {"type": "image_url", "image_url": {"url": "data:%s;base64,%s" % (mime, b)}} for b, mime in got]) if got else text})
            continue
        if m["role"] == "assistant" and m.get("tool_calls"):
            out.append({"role": "assistant", "content": m.get("content") or "", "tool_calls": [
                {"id": tc["id"], "type": "function",
                 "function": {"name": tc["function"]["name"],
                              "arguments": tc["function"]["arguments"] if isinstance(tc["function"]["arguments"], str)
                              else json.dumps(tc["function"]["arguments"])}} for tc in m["tool_calls"]]})
        elif m["role"] == "tool":
            out.append({"role": "tool", "tool_call_id": m["tool_call_id"], "content": m.get("content") or ""})
        else:
            out.append({"role": m["role"], "content": m.get("content") or ""})
    return out


def _openai(mcfg, messages, tools, api_key):
    base = mcfg["base_url"].rstrip("/")
    body = {"model": mcfg["model"], "messages": _to_openai_messages(messages, _sees(mcfg, messages, api_key)), "stream": True,
            "stream_options": {"include_usage": True}}
    for k in ("temperature", "max_tokens"):
        if k in mcfg:
            body[k] = mcfg[k]
    if tools:
        body["tools"] = _tool_specs(tools)
    body.update(mcfg.get("extra_body", {}))
    headers = {"Authorization": "Bearer " + api_key} if api_key else {}
    try:
        resp = _post(base + "/chat/completions", body, headers)
    except LLMError as e:
        if e.status == 400 and "stream_options" in e.detail:
            body.pop("stream_options")
            resp = _post(base + "/chat/completions", body, headers)
        else:
            raise
    acc = {}
    usage = None
    with resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            d = json.loads(data)
            if d.get("error"):
                raise LLMError(str(d["error"]))
            if d.get("usage"):
                usage = {"prompt": d["usage"].get("prompt_tokens", 0), "completion": d["usage"].get("completion_tokens", 0)}
            for ch in d.get("choices") or []:
                delta = ch.get("delta") or {}
                think = delta.get("reasoning_content") or delta.get("reasoning")
                if think:
                    yield ("thinking", think)
                if delta.get("content"):
                    yield ("text", delta["content"])
                for tc in delta.get("tool_calls") or []:
                    c = acc.setdefault(tc.get("index", 0), {"id": "", "name": "", "args": ""})
                    if tc.get("id"):
                        c["id"] = tc["id"]
                    f = tc.get("function") or {}
                    if f.get("name"):
                        c["name"] = f["name"]
                    if f.get("arguments"):
                        c["args"] += f["arguments"]
    if usage:
        yield ("usage", usage)
    if acc:
        yield ("tool_calls", [_call(c["id"], c["name"], c["args"]) for _, c in sorted(acc.items())])


class Cancelled(LLMError):
    """The request was dropped because the user interrupted (cancel Event set)."""


def stream_chat(mcfg, messages, tools, api_key=None, cancel=None):
    if mcfg.get("api_key_env") and not (api_key or "").strip():
        from .config import missing_key_help
        raise LLMError("no API key for this model: " + missing_key_help(mcfg["api_key_env"]))
    gen = (_ollama if mcfg["provider"] == "ollama" else _openai)(mcfg, messages, tools, api_key)
    try:
        for item in gen:
            if cancel is not None and cancel.is_set():
                raise Cancelled("cancelled")
            yield item
    finally:
        gen.close()

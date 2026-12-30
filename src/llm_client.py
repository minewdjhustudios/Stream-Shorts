"""
One LLM client with ROLE routing  [overhaul 13.8, 18.2].

    chunk   : stage 1, reads 10-minute transcript chunks (small local model is fine)
    judge   : stage 2, scores the shortlist (point this at a bigger local model or a hosted one)
    ranker  : compares the shortlist against each other
    viewer  : the cold-viewer test (one sentence or UNCLEAR)
    title   : title regeneration
    vision  : optional frame spot-check (an Ollama vision model)

Each role is configured in settings.LLM_ROLES. Backends: "ollama" (/api/generate) and "openai" (any OpenAI-compatible
/chat/completions endpoint, key from the env var in settings.LLM_API_KEY_ENV). The VOD project's llm_client.py routes by
role in the same way, so the two can later be merged into one shared module.
"""
import os
import sys
import json
import base64
import requests

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'config')))
import settings


def role_config(role):
    base = dict(settings.LLM_ROLES.get("chunk", {}))
    base.update(settings.LLM_ROLES.get(role, {}))
    return base


def role_enabled(role):
    return bool(role_config(role).get("model"))


def generate(role, prompt, schema=None, json_mode=True, temperature=None, num_predict=None, images=None, timeout=None):
    """Returns (text, meta). Raises requests exceptions on transport errors (callers decide how to retry).
    schema = JSON schema dict -> enforced structured output where the backend supports it."""
    cfg = role_config(role)
    timeout = timeout or settings.LLM_REQUEST_TIMEOUT
    temp = cfg.get("temperature", settings.OLLAMA_TEMPERATURE) if temperature is None else temperature
    npred = num_predict or settings.OLLAMA_NUM_PREDICT
    if cfg.get("backend") == "openai":
        headers = {"Content-Type": "application/json"}
        key = os.environ.get(settings.LLM_API_KEY_ENV, "")
        if key:
            headers["Authorization"] = f"Bearer {key}"
        body = {"model": cfg["model"], "temperature": temp, "max_tokens": npred,
                "messages": [{"role": "user", "content": prompt}]}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        r = requests.post(cfg["url"], headers=headers, json=body, timeout=timeout)
        r.raise_for_status()
        data = r.json()
        return data["choices"][0]["message"]["content"], {"prompt_tokens": (data.get("usage") or {}).get("prompt_tokens")}
    payload = {"model": cfg["model"], "prompt": prompt, "stream": False,
               "options": {"temperature": temp, "num_predict": npred, "num_ctx": settings.OLLAMA_NUM_CTX}}
    if images:
        payload["images"] = [base64.b64encode(open(p, "rb").read()).decode("ascii") if isinstance(p, str) else p for p in images]
    if json_mode and settings.OLLAMA_JSON_MODE:
        payload["format"] = schema if (schema and settings.OLLAMA_STRUCTURED_OUTPUT) else "json"
    r = requests.post(cfg["url"], json=payload, timeout=timeout)
    r.raise_for_status()
    data = r.json()
    return data.get("response", ""), {"prompt_tokens": data.get("prompt_eval_count")}


def generate_json(role, prompt, schema=None, retries=None, **kw):
    """Calls the model and parses JSON. One stricter retry when the answer is not valid JSON  [18.2].
    Returns (obj_or_None, raw_text)."""
    retries = settings.LLM_PARSE_RETRIES if retries is None else retries
    raw = ""
    for attempt in range(retries + 1):
        p = prompt if attempt == 0 else (prompt + "\n\nIMPORTANT: your previous answer was not valid JSON. Reply with ONLY one "
                                         "complete, valid JSON object matching the requested shape. No prose, no fences, "
                                         "shorter text fields.")
        raw, _ = generate(role, p, schema=schema, json_mode=True, **kw)
        obj = parse_json_loose(raw)
        if obj is not None:
            return obj, raw
        print(f"[LLM] {role}: JSON parse failed on attempt {attempt + 1}.")
    return None, raw


def parse_json_loose(text):
    import re
    text = (text or "").strip()
    stripped = re.sub(r"^`{3}(json)?|`{3}$", "", text, flags=re.MULTILINE).strip()
    for cand in (stripped,):
        try:
            return json.loads(cand)
        except json.JSONDecodeError:
            pass
    m = re.search(r"(\{.*\}|\[.*\])", stripped, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            pass
    return None

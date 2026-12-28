import math
import os
import requests

PROVIDER_DEFAULTS = {
    "Offline Preview (No API)": "",
    "Gemini": "gemini-3.5-flash-lite",
    "Groq": "llama-3.1-8b-instant",
    "xAI Grok": "grok-2-latest",
}

ENV_KEY_MAP = {
    "Gemini": "GEMINI_API_KEY",
    "Groq": "GROQ_API_KEY",
    "xAI Grok": "XAI_API_KEY",
}


def estimate_tokens(text):
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4))


def get_env_api_key(provider):
    env_name = ENV_KEY_MAP.get(provider)
    if not env_name:
        return ""
    return os.environ.get(env_name, "")


def build_rag_prompt(question, retrieved_memories):
    if len(retrieved_memories) == 0:
        context_block = "(No matching memories retrieved.)"
    else:
        lines = []
        for rank, item in enumerate(retrieved_memories, start=1):
            lines.append(
                f"[Memory {rank} | ID #{item['id']} | Imp {item['importance']}] {item['text']}"
            )
        context_block = "\n".join(lines)

    prompt = (
        "You are an AI assistant using AgentRAM external memory.\n"
        "Answer the user's question concisely using the retrieved memories below. "
        "If the memories don't contain the answer, say so clearly.\n\n"
        f"Retrieved Context:\n{context_block}\n\n"
        f"User Question: {question}"
    )
    return prompt


def compute_context_stats(question, retrieved_memories, total_memories_count, total_stored_chars):
    prompt = build_rag_prompt(question, retrieved_memories)
    full_prompt_chars = total_stored_chars + len(question) + 180
    full_tokens = max(1, math.ceil(full_prompt_chars / 4))
    retrieved_context_chars = sum(len(m["text"]) for m in retrieved_memories)
    retrieved_tokens = estimate_tokens(prompt)
    saved_tokens = max(0, full_tokens - retrieved_tokens)
    reduction_pct = (saved_tokens / full_tokens) * 100.0 if full_tokens > 0 else 0.0

    return {
        "prompt": prompt,
        "full_memory_count": total_memories_count,
        "retrieved_count": len(retrieved_memories),
        "full_tokens": full_tokens,
        "retrieved_tokens": retrieved_tokens,
        "context_only_tokens": estimate_tokens(" " * retrieved_context_chars),
        "saved_tokens": saved_tokens,
        "reduction_pct": reduction_pct,
    }


def _call_gemini(prompt, api_key, model):
    clean_model = model.removeprefix("models/").strip()
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{clean_model}:generateContent"
    headers = {"Content-Type": "application/json"}
    params = {"key": api_key}
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.2, "maxOutputTokens": 2048},
    }
    resp = requests.post(url, headers=headers, params=params, json=payload, timeout=30)
    if resp.status_code != 200:
        return None, f"Gemini API error ({resp.status_code}): {resp.text[:300]}"
    data = resp.json()
    try:
        candidate = data["candidates"][0]
        parts = candidate["content"]["parts"]
        text_parts = [p["text"] for p in parts if isinstance(p, dict) and p.get("text") and not p.get("thought")]
        text = "\n".join(text_parts).strip() if text_parts else parts[0]["text"].strip()
        if candidate.get("finishReason") == "MAX_TOKENS":
            text += "\n\n[Truncated: hit maxOutputTokens limit]"
        usage = data.get("usageMetadata", {})
        return {
            "text": text,
            "prompt_tokens": usage.get("promptTokenCount"),
            "output_tokens": usage.get("candidatesTokenCount"),
        }, None
    except (KeyError, IndexError, TypeError):
        return None, f"Unexpected Gemini response format: {str(data)[:300]}"


def _call_openai_compatible(base_url, provider_name, prompt, api_key, model):
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.2,
        "max_tokens": 1024,
    }
    resp = requests.post(base_url, headers=headers, json=payload, timeout=30)
    if resp.status_code != 200:
        return None, f"{provider_name} API error ({resp.status_code}): {resp.text[:300]}"
    data = resp.json()
    try:
        text = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        return {
            "text": text.strip(),
            "prompt_tokens": usage.get("prompt_tokens"),
            "output_tokens": usage.get("completion_tokens"),
        }, None
    except (KeyError, IndexError, TypeError):
        return None, f"Unexpected {provider_name} response format: {str(data)[:300]}"


def generate_answer(provider, prompt, retrieved_memories, api_key="", model=""):
    if provider == "Offline Preview (No API)" or not api_key.strip():
        if len(retrieved_memories) == 0:
            preview = (
                "Offline Preview: No matching memories were retrieved, so an AI model "
                "would not receive relevant context."
            )
        else:
            top = retrieved_memories[0]
            preview = (
                f"Offline Preview (no API key entered). Top retrieved memory "
                f"(#{top['id']}, importance {top['importance']}):\n\n> {top['text']}\n\n"
                "Enter a Gemini, Groq, or xAI Grok API key in the sidebar to generate a live AI answer "
                "from the exact prompt shown below."
            )
        return {"text": preview, "prompt_tokens": None, "output_tokens": None, "mode": "offline"}, None

    chosen_model = model.strip() or PROVIDER_DEFAULTS.get(provider, "")
    try:
        if provider == "Gemini":
            result, err = _call_gemini(prompt, api_key.strip(), chosen_model)
        elif provider == "Groq":
            result, err = _call_openai_compatible(
                "https://api.groq.com/openai/v1/chat/completions",
                "Groq",
                prompt,
                api_key.strip(),
                chosen_model,
            )
        elif provider == "xAI Grok":
            result, err = _call_openai_compatible(
                "https://api.x.ai/v1/chat/completions",
                "xAI Grok",
                prompt,
                api_key.strip(),
                chosen_model,
            )
        else:
            return None, f"Unsupported provider: {provider}"
    except requests.RequestException as exc:
        return None, f"Network error calling {provider}: {exc}"

    if err:
        return None, err
    result["mode"] = "live"
    return result, None

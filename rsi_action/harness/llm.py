"""Multi-provider LLM client for the RSI-Action harness.

Supports:
1. OpenAI & OpenAI-compatible HTTP APIs (OpenAI, OpenRouter, vLLM, Ollama, LiteLLM, etc.)
   via `OPENAI_API_KEY` / `OPENAI_BASE_URL` or `RSI_LLM_API_KEY` / `RSI_LLM_BASE_URL`.
2. Anthropic Messages HTTP API (`https://api.anthropic.com/v1/messages`)
   via `ANTHROPIC_API_KEY`.
3. Optional fallback to a locally authenticated CLI (`claude` or `agent` on `PATH`,
   or custom binary via `RSI_LLM_CLI`) when no HTTP API credentials are configured.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


OPENAI_DEFAULT_BASE_URL = "https://api.openai.com/v1"
ANTHROPIC_DEFAULT_BASE_URL = "https://api.anthropic.com/v1"
OPENAI_DEFAULT_MODEL = "gpt-4o"
ANTHROPIC_DEFAULT_MODEL = "claude-sonnet-4-6"


def extract_json_object(text: str) -> dict[str, Any]:
    """Robustly extract a JSON object from LLM text (with or without markdown fences)."""
    cleaned = text.strip()
    # Try fenced json block first
    fenced = re.findall(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", cleaned)
    for candidate in reversed(fenced):
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue

    # Try direct parse
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    # Balanced-brace scan for outermost JSON object
    start = cleaned.find("{")
    while start != -1:
        depth = 0
        in_str = False
        esc = False
        for idx in range(start, len(cleaned)):
            ch = cleaned[idx]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        snippet = cleaned[start : idx + 1]
                        try:
                            obj = json.loads(snippet)
                            if isinstance(obj, dict):
                                return obj
                        except json.JSONDecodeError:
                            break
        start = cleaned.find("{", start + 1)

    raise ValueError(f"Could not parse JSON object from LLM response (len={len(text)}): {text[:400]!r}")


def _find_cli_binary() -> str | None:
    """Locate an optional headless LLM CLI binary from env or standard user PATH."""
    explicit = os.environ.get("RSI_LLM_CLI", "").strip()
    if explicit:
        resolved = shutil.which(explicit)
        if resolved:
            return resolved
        if Path(explicit).is_file():
            return explicit
        return None

    for candidate in ("claude", "agent"):
        resolved = shutil.which(candidate)
        if resolved:
            return resolved
        user_local = Path.home() / ".local" / "bin" / candidate
        if user_local.is_file() and os.access(user_local, os.X_OK):
            return str(user_local)
    return None


class LLMClient:
    """Zero-dependency HTTP + optional CLI completion client supporting OpenAI and Anthropic."""

    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        provider: str | None = None,
        timeout_s: int = 240,
    ):
        self.explicit_model = model
        self.explicit_base_url = base_url
        self.explicit_api_key = api_key
        self.explicit_provider = provider
        self.timeout_s = timeout_s
        self._http_disabled_reason: str | None = None

    def _resolve_http_config(self) -> tuple[str, str, str | None, str] | None:
        """Return `(provider, base_url, api_key, model)` if an HTTP provider is configured, else `None`."""
        prov = (self.explicit_provider or os.environ.get("RSI_LLM_PROVIDER", "")).strip().lower()
        env_model = (self.explicit_model or os.environ.get("RSI_LLM_MODEL", "")).strip()

        rsi_url = (self.explicit_base_url or os.environ.get("RSI_LLM_BASE_URL", "")).strip()
        rsi_key = (self.explicit_api_key or os.environ.get("RSI_LLM_API_KEY", "")).strip()
        openai_url = os.environ.get("OPENAI_BASE_URL", "").strip()
        openai_key = os.environ.get("OPENAI_API_KEY", "").strip()
        anthropic_url = os.environ.get("ANTHROPIC_BASE_URL", "").strip()
        anthropic_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()

        if prov == "cli":
            return None

        if prov == "anthropic" or (
            not prov
            and not rsi_url
            and not rsi_key
            and not openai_key
            and not openai_url
            and anthropic_key
        ):
            key = rsi_key or anthropic_key
            if not key:
                return None
            url = (rsi_url or anthropic_url or ANTHROPIC_DEFAULT_BASE_URL).rstrip("/")
            return ("anthropic", url, key, env_model or ANTHROPIC_DEFAULT_MODEL)

        if prov == "openai" or rsi_url or rsi_key or openai_key or openai_url:
            key = rsi_key or openai_key or None
            url = (rsi_url or openai_url or OPENAI_DEFAULT_BASE_URL).rstrip("/")
            # Allow local unauthenticated servers (e.g. Ollama / vLLM) when a custom base URL is set
            if key is None and url == OPENAI_DEFAULT_BASE_URL:
                return None
            return ("openai", url, key, env_model or OPENAI_DEFAULT_MODEL)

        return None

    def _call_http(self, system_prompt: str, user_prompt: str, temperature: float) -> str:
        if self._http_disabled_reason is not None:
            raise RuntimeError(self._http_disabled_reason)

        cfg = self._resolve_http_config()
        if cfg is None:
            raise RuntimeError(
                "No HTTP LLM credentials configured (set OPENAI_API_KEY, ANTHROPIC_API_KEY, "
                "or RSI_LLM_BASE_URL + RSI_LLM_API_KEY)"
            )

        provider, base_url, api_key, model = cfg
        if provider == "anthropic":
            url = f"{base_url}/messages" if not base_url.endswith("/messages") else base_url
            body: dict[str, Any] = {
                "model": model,
                "max_tokens": int(os.environ.get("RSI_LLM_MAX_TOKENS", "8192")),
                "temperature": temperature,
                "system": system_prompt,
                "messages": [{"role": "user", "content": user_prompt}],
            }
            headers = {
                "x-api-key": api_key or "",
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            }
        else:
            url = (
                f"{base_url}/chat/completions"
                if not base_url.endswith("/chat/completions")
                else base_url
            )
            body = {
                "model": model,
                "temperature": temperature,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
            headers = {"Content-Type": "application/json"}
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"

        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403):
                self._http_disabled_reason = f"LLM HTTP {exc.code} (unauthorized); disabling HTTP provider"
            raise

        if provider == "anthropic":
            blocks = payload.get("content", [])
            texts = [b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("type") == "text"]
            return "".join(texts).strip()
        return str(payload["choices"][0]["message"]["content"])

    def _call_cli_fallback(self, system_prompt: str, user_prompt: str) -> str:
        if os.environ.get("RSI_DISABLE_CLI_FALLBACK", "").strip().lower() in ("1", "true", "yes"):
            raise RuntimeError("CLI fallback disabled via RSI_DISABLE_CLI_FALLBACK")

        cli_bin = _find_cli_binary()
        if not cli_bin:
            raise RuntimeError(
                "No LLM provider available: set OPENAI_API_KEY, ANTHROPIC_API_KEY, "
                "or RSI_LLM_BASE_URL + RSI_LLM_API_KEY (or install a supported CLI on PATH)"
            )

        combined_prompt = (
            f"<system_instructions>\n{system_prompt}\n"
            "IMPORTANT: Do NOT call any tools or read any files; everything you need is in this prompt. "
            "Respond directly and immediately with ONLY the requested output.\n</system_instructions>\n\n"
            f"{user_prompt}"
        )

        bin_name = Path(cli_bin).name
        cli_model = os.environ.get("RSI_CLI_MODEL", "").strip()
        if bin_name == "agent":
            cmd = [cli_bin, "-p", "--trust", "--mode", "ask"]
            if cli_model:
                cmd.extend(["--model", cli_model])
            cmd.append(combined_prompt)
        else:
            cmd = [cli_bin, "-p"]
            if cli_model:
                cmd.extend(["--model", cli_model])
            cmd.append(combined_prompt)

        proc = subprocess.run(
            cmd,
            cwd=tempfile.gettempdir(),
            capture_output=True,
            text=True,
            timeout=self.timeout_s,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"{bin_name} CLI exited {proc.returncode}: {proc.stderr[:400]}")
        return proc.stdout.strip()

    def complete_text(self, system_prompt: str, user_prompt: str, temperature: float = 0.4) -> str:
        last_err: Exception | None = None
        for attempt in range(3):
            try:
                return self._call_http(system_prompt, user_prompt, temperature)
            except Exception as http_exc:
                last_err = http_exc
                try:
                    return self._call_cli_fallback(system_prompt, user_prompt)
                except Exception as cli_exc:
                    # Preserve the HTTP error when HTTP was explicitly configured and CLI isn't installed
                    if self._resolve_http_config() is not None and "No LLM provider available" in str(cli_exc):
                        last_err = http_exc
                    else:
                        last_err = cli_exc
                    time.sleep(2 * (attempt + 1))
        raise RuntimeError(f"LLM completion failed after retries: {last_err}")

    def complete_json(self, system_prompt: str, user_prompt: str, temperature: float = 0.4) -> dict[str, Any]:
        prompt = (
            user_prompt
            + "\n\nReturn ONLY a single valid JSON object (no prose outside ```json ... ```)."
        )
        last_err: Exception | None = None
        for attempt in range(3):
            raw = self.complete_text(system_prompt, prompt, temperature=temperature)
            try:
                return extract_json_object(raw)
            except Exception as exc:
                last_err = exc
                prompt = (
                    user_prompt
                    + f"\n\nYour previous reply failed JSON parsing ({exc}). "
                    "Output strictly valid JSON matching the schema with properly escaped strings."
                )
        raise RuntimeError(f"Failed to obtain valid JSON from LLM: {last_err}")

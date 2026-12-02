"""Resilient multi-provider LLM client for the RSI-Action harness.

Supports:
1. Internal ML Platform LLM Gateway (https://llm-gateway.simulprod.com/llm-gateway-internal/v1)
   via $LCA_TOKEN or ~/.config/llm-gateway/lca_token
2. Any OpenAI-compatible HTTP endpoint ($RSI_LLM_BASE_URL + $RSI_LLM_API_KEY)
3. Automatic fallback to the authenticated headless Cursor `agent -p --mode ask` CLI
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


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


class LLMClient:
    def __init__(
        self,
        model: str | None = None,
        gateway_url: str | None = None,
        timeout_s: int = 240,
    ):
        self.model = model or os.environ.get("RSI_LLM_MODEL", "claude-sonnet-4-6")
        self.gateway_url = (
            gateway_url
            or os.environ.get("RSI_LLM_BASE_URL")
            or "https://llm-gateway.simulprod.com/llm-gateway-internal/v1"
        ).rstrip("/")
        self.timeout_s = timeout_s
        self.agent_bin = shutil.which("agent") or "/home/builder/.local/bin/agent"
        self.cli_model = os.environ.get("RSI_CLI_MODEL", "claude-sonnet-5-5-high")
        self._http_disabled_reason: str | None = None

    def _resolve_gateway_token(self) -> str | None:
        if os.environ.get("RSI_LLM_API_KEY"):
            return os.environ["RSI_LLM_API_KEY"].strip()
        if os.environ.get("LCA_TOKEN"):
            return os.environ["LCA_TOKEN"].strip()
        token_file = Path(os.path.expanduser("~/.config/llm-gateway/lca_token"))
        if token_file.exists():
            tok = token_file.read_text().strip()
            if tok:
                return tok
        return None

    def _call_http_gateway(self, system_prompt: str, user_prompt: str, temperature: float) -> str:
        if self._http_disabled_reason is not None:
            raise RuntimeError(self._http_disabled_reason)
        token = self._resolve_gateway_token()
        if not token:
            self._http_disabled_reason = "No gateway token configured"
            raise RuntimeError(self._http_disabled_reason)

        url = f"{self.gateway_url}/chat/completions"
        body = {
            "model": self.model,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
                return str(payload["choices"][0]["message"]["content"])
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403):
                self._http_disabled_reason = f"Gateway HTTP {exc.code} (expired LCA token); falling back to agent CLI"
            raise

    def _call_cursor_agent_cli(self, system_prompt: str, user_prompt: str) -> str:
        if not Path(self.agent_bin).exists():
            raise RuntimeError(f"Neither HTTP LLM Gateway nor agent CLI ({self.agent_bin}) is available")

        combined_prompt = (
            f"<system_instructions>\n{system_prompt}\n"
            "IMPORTANT: Do NOT call any tools or read any files; everything you need is in this prompt. "
            "Respond directly and immediately with ONLY the requested output.\n</system_instructions>\n\n"
            f"{user_prompt}"
        )
        cmd = [
            self.agent_bin,
            "-p",
            "--trust",
            "--mode",
            "ask",
            "--model",
            self.cli_model,
            combined_prompt,
        ]
        # Run in /tmp so the ask-mode CLI doesn't waste time indexing large workspace artifacts
        proc = subprocess.run(
            cmd,
            cwd="/tmp",
            capture_output=True,
            text=True,
            timeout=self.timeout_s,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"agent CLI exited {proc.returncode}: {proc.stderr[:400]}")
        return proc.stdout.strip()

    def complete_text(self, system_prompt: str, user_prompt: str, temperature: float = 0.4) -> str:
        last_err: Exception | None = None
        for attempt in range(3):
            try:
                return self._call_http_gateway(system_prompt, user_prompt, temperature)
            except Exception as http_exc:
                last_err = http_exc
                try:
                    return self._call_cursor_agent_cli(system_prompt, user_prompt)
                except Exception as cli_exc:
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

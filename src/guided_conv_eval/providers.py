"""Zero-SDK async HTTP clients for OpenAI, Anthropic, and Google Gemini with unified tool calling."""

from __future__ import annotations

import asyncio
import json
import os
import re
import uuid
from dataclasses import dataclass, field
from typing import Any, Literal

import httpx

ProviderName = Literal["openai", "anthropic", "gemini"]

# Transparent per-1M-token USD cost estimates (input, output) for cost-frontier reporting.
PRICE_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-4.1": (2.00, 8.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "claude-sonnet-5-6": (3.00, 15.00),
    "gemini-3.5-flash": (0.15, 0.60),
}


def estimate_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    inp_rate, out_rate = PRICE_PER_1M.get(model, (1.00, 4.00))
    return (input_tokens * inp_rate + output_tokens * out_rate) / 1_000_000.0


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]
    raw_arguments: str = ""
    thought_signature: str | None = None


@dataclass
class ChatTurnResponse:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    stop_reason: str = ""
    raw_model: str = ""


def _resolve_api_key(provider: ProviderName) -> str:
    if provider == "openai":
        key = os.environ.get("OPENAI_API_KEY", "")
    elif provider == "anthropic":
        key = os.environ.get("ANTHROPIC_API_KEY", "")
    else:
        key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY", "")
    if not key:
        raise RuntimeError(f"Missing API key environment variable for provider '{provider}'.")
    return key


async def _post_with_retry(
    client: httpx.AsyncClient,
    url: str,
    *,
    headers: dict[str, str],
    payload: dict[str, Any],
    max_attempts: int = 6,
) -> dict[str, Any]:
    last_err: Exception | None = None
    for attempt in range(max_attempts):
        try:
            resp = await client.post(url, headers=headers, json=payload, timeout=90.0)
            if resp.status_code == 200:
                return resp.json()
            if resp.status_code in (429, 500, 502, 503, 504, 529):
                retry_after = resp.headers.get("retry-after")
                delay = float(retry_after) if retry_after and retry_after.replace(".", "", 1).isdigit() else min(20.0, 1.5 * (2**attempt))
                await asyncio.sleep(delay)
                last_err = RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
                continue
            raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:500]}")
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            last_err = exc
            await asyncio.sleep(min(15.0, 1.5 * (2**attempt)))
    raise RuntimeError(f"Provider request failed after {max_attempts} attempts: {last_err}")


def _parse_json_args(raw: Any) -> tuple[dict[str, Any], str]:
    if isinstance(raw, dict):
        return raw, json.dumps(raw)
    if not isinstance(raw, str):
        return {}, str(raw)
    try:
        parsed = json.loads(raw)
        return (parsed if isinstance(parsed, dict) else {}), raw
    except json.JSONDecodeError:
        return {}, raw


class LLMClient:
    """Unified multi-turn tool-calling client across OpenAI, Anthropic, and Gemini."""

    def __init__(self, provider: ProviderName, model: str, *, client: httpx.AsyncClient | None = None) -> None:
        self.provider: ProviderName = provider
        self.model = model
        self.api_key = _resolve_api_key(provider)
        self._owns_client = client is None
        self.client = client or httpx.AsyncClient()

    async def aclose(self) -> None:
        if self._owns_client:
            await self.client.aclose()

    async def complete(
        self,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        force_tool: str | None = None,
        max_tokens: int = 1024,
        json_mode: bool = False,
    ) -> ChatTurnResponse:
        if self.provider == "openai":
            return await self._complete_openai(
                system_prompt=system_prompt,
                messages=messages,
                tools=tools,
                force_tool=force_tool,
                max_tokens=max_tokens,
                json_mode=json_mode,
            )
        if self.provider == "anthropic":
            return await self._complete_anthropic(
                system_prompt=system_prompt,
                messages=messages,
                tools=tools,
                force_tool=force_tool,
                max_tokens=max_tokens,
            )
        return await self._complete_gemini(
            system_prompt=system_prompt,
            messages=messages,
            tools=tools,
            force_tool=force_tool,
            max_tokens=max_tokens,
            json_mode=json_mode,
        )

    async def _complete_openai(
        self,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        force_tool: str | None,
        max_tokens: int,
        json_mode: bool,
    ) -> ChatTurnResponse:
        oai_msgs: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        for m in messages:
            role = m["role"]
            if role == "user":
                oai_msgs.append({"role": "user", "content": m["content"]})
            elif role == "assistant":
                entry: dict[str, Any] = {"role": "assistant", "content": m.get("content") or ""}
                tcs = m.get("tool_calls") or []
                if tcs:
                    entry["tool_calls"] = [
                        {
                            "id": tc["id"],
                            "type": "function",
                            "function": {
                                "name": tc["name"],
                                "arguments": json.dumps(tc["arguments"]),
                            },
                        }
                        for tc in tcs
                    ]
                oai_msgs.append(entry)
            elif role == "tool":
                oai_msgs.append(
                    {
                        "role": "tool",
                        "tool_call_id": m["tool_call_id"],
                        "content": m["content"],
                    }
                )

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": oai_msgs,
            "temperature": 0,
            "max_tokens": max_tokens,
        }
        if json_mode and not tools:
            payload["response_format"] = {"type": "json_object"}
        if tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t["name"],
                        "description": t["description"],
                        "parameters": t["parameters"],
                    },
                }
                for t in tools
            ]
            if force_tool:
                payload["tool_choice"] = {"type": "function", "function": {"name": force_tool}}
            else:
                payload["tool_choice"] = "auto"

        data = await _post_with_retry(
            self.client,
            "https://api.openai.com/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            payload=payload,
        )
        choice = data["choices"][0]
        msg = choice["message"]
        usage = data.get("usage") or {}
        tcs_out: list[ToolCall] = []
        for tc in msg.get("tool_calls") or []:
            args, raw_s = _parse_json_args(tc["function"].get("arguments", "{}"))
            tcs_out.append(
                ToolCall(
                    id=tc["id"],
                    name=tc["function"]["name"],
                    arguments=args,
                    raw_arguments=raw_s,
                )
            )
        return ChatTurnResponse(
            text=(msg.get("content") or "").strip(),
            tool_calls=tcs_out,
            input_tokens=int(usage.get("prompt_tokens") or 0),
            output_tokens=int(usage.get("completion_tokens") or 0),
            stop_reason=str(choice.get("finish_reason") or ""),
            raw_model=str(data.get("model") or self.model),
        )

    async def _complete_anthropic(
        self,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        force_tool: str | None,
        max_tokens: int,
    ) -> ChatTurnResponse:
        ant_msgs: list[dict[str, Any]] = []
        i = 0
        while i < len(messages):
            m = messages[i]
            role = m["role"]
            if role == "user":
                ant_msgs.append({"role": "user", "content": m["content"]})
                i += 1
            elif role == "assistant":
                blocks: list[dict[str, Any]] = []
                if m.get("content"):
                    blocks.append({"type": "text", "text": m["content"]})
                for tc in m.get("tool_calls") or []:
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": tc["id"],
                            "name": tc["name"],
                            "input": tc["arguments"],
                        }
                    )
                if not blocks:
                    blocks.append({"type": "text", "text": " "})
                ant_msgs.append({"role": "assistant", "content": blocks})
                i += 1
            elif role == "tool":
                # Batch consecutive tool results into a single Anthropic user message
                tr_blocks: list[dict[str, Any]] = []
                while i < len(messages) and messages[i]["role"] == "tool":
                    tm = messages[i]
                    tr_blocks.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": tm["tool_call_id"],
                            "content": tm["content"],
                        }
                    )
                    i += 1
                ant_msgs.append({"role": "user", "content": tr_blocks})
            else:
                i += 1

        # Claude 5.x models reject temperature and need generous max_tokens headroom
        is_claude_5 = bool(re.search(r"claude-.*-5", self.model, re.I))
        eff_max_tokens = max(max_tokens, 2048) if is_claude_5 else max_tokens
        payload: dict[str, Any] = {
            "model": self.model,
            "system": system_prompt,
            "messages": ant_msgs,
            "max_tokens": eff_max_tokens,
        }
        if not is_claude_5:
            payload["temperature"] = 0
        if tools:
            payload["tools"] = [
                {
                    "name": t["name"],
                    "description": t["description"],
                    "input_schema": t["parameters"],
                }
                for t in tools
            ]
            if force_tool:
                payload["tool_choice"] = {"type": "tool", "name": force_tool}
            else:
                payload["tool_choice"] = {"type": "auto"}

        data = await _post_with_retry(
            self.client,
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            },
            payload=payload,
        )
        texts: list[str] = []
        tcs_out: list[ToolCall] = []
        for blk in data.get("content") or []:
            btype = blk.get("type")
            if btype == "text" and blk.get("text"):
                texts.append(blk["text"])
            elif btype == "tool_use":
                args, raw_s = _parse_json_args(blk.get("input", {}))
                tcs_out.append(
                    ToolCall(
                        id=str(blk.get("id") or f"tc_{uuid.uuid4().hex[:8]}"),
                        name=str(blk["name"]),
                        arguments=args,
                        raw_arguments=raw_s,
                    )
                )
        usage = data.get("usage") or {}
        return ChatTurnResponse(
            text="\n".join(texts).strip(),
            tool_calls=tcs_out,
            input_tokens=int(usage.get("input_tokens") or 0),
            output_tokens=int(usage.get("output_tokens") or 0),
            stop_reason=str(data.get("stop_reason") or ""),
            raw_model=str(data.get("model") or self.model),
        )

    async def _complete_gemini(
        self,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        force_tool: str | None,
        max_tokens: int,
        json_mode: bool,
    ) -> ChatTurnResponse:
        contents: list[dict[str, Any]] = []
        i = 0
        while i < len(messages):
            m = messages[i]
            role = m["role"]
            if role == "user":
                contents.append({"role": "user", "parts": [{"text": m["content"]}]})
                i += 1
            elif role == "assistant":
                parts: list[dict[str, Any]] = []
                if m.get("content"):
                    parts.append({"text": m["content"]})
                for tc in m.get("tool_calls") or []:
                    part: dict[str, Any] = {
                        "functionCall": {
                            "name": tc["name"],
                            "args": tc["arguments"],
                        }
                    }
                    if tc.get("thought_signature"):
                        part["thoughtSignature"] = tc["thought_signature"]
                    parts.append(part)
                if not parts:
                    parts.append({"text": " "})
                contents.append({"role": "model", "parts": parts})
                i += 1
            elif role == "tool":
                fparts: list[dict[str, Any]] = []
                while i < len(messages) and messages[i]["role"] == "tool":
                    tm = messages[i]
                    try:
                        resp_obj = json.loads(tm["content"])
                        if not isinstance(resp_obj, dict):
                            resp_obj = {"result": resp_obj}
                    except Exception:
                        resp_obj = {"result": tm["content"]}
                    fparts.append(
                        {
                            "functionResponse": {
                                "name": tm["tool_name"],
                                "response": resp_obj,
                            }
                        }
                    )
                    i += 1
                contents.append({"role": "user", "parts": fparts})
            else:
                i += 1

        gen_cfg: dict[str, Any] = {
            "temperature": 0,
            "maxOutputTokens": max(max_tokens, 2048),
        }
        if json_mode and not tools:
            gen_cfg["responseMimeType"] = "application/json"

        payload: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": contents,
            "generationConfig": gen_cfg,
        }
        if tools:
            payload["tools"] = [
                {
                    "functionDeclarations": [
                        {
                            "name": t["name"],
                            "description": t["description"],
                            "parametersJsonSchema": t["parameters"],
                        }
                        for t in tools
                    ]
                }
            ]
            if force_tool:
                payload["toolConfig"] = {
                    "functionCallingConfig": {
                        "mode": "ANY",
                        "allowedFunctionNames": [force_tool],
                    }
                }
            else:
                payload["toolConfig"] = {"functionCallingConfig": {"mode": "AUTO"}}

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        data = await _post_with_retry(
            self.client,
            url,
            headers={
                "x-goog-api-key": self.api_key,
                "Content-Type": "application/json",
            },
            payload=payload,
        )
        cands = data.get("candidates") or []
        texts: list[str] = []
        tcs_out: list[ToolCall] = []
        finish_reason = ""
        if cands:
            c0 = cands[0]
            finish_reason = str(c0.get("finishReason") or "")
            for part in (c0.get("content") or {}).get("parts") or []:
                if part.get("thought"):
                    continue
                if "text" in part and part["text"]:
                    texts.append(part["text"])
                if "functionCall" in part:
                    fc = part["functionCall"]
                    args, raw_s = _parse_json_args(fc.get("args", {}))
                    tcs_out.append(
                        ToolCall(
                            id=f"gem_{uuid.uuid4().hex[:10]}",
                            name=str(fc["name"]),
                            arguments=args,
                            raw_arguments=raw_s,
                            thought_signature=part.get("thoughtSignature"),
                        )
                    )
        usage = data.get("usageMetadata") or {}
        return ChatTurnResponse(
            text="\n".join(texts).strip(),
            tool_calls=tcs_out,
            input_tokens=int(usage.get("promptTokenCount") or 0),
            output_tokens=int(usage.get("candidatesTokenCount") or 0),
            stop_reason=finish_reason,
            raw_model=self.model,
        )

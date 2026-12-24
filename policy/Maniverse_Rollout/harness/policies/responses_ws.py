"""Persistent OpenAI Responses API WebSocket policy provider.

Maintains one persistent ``wss://api.openai.com/v1/responses`` connection across an episode:
1. Optionally pre-warms static ``instructions`` and function ``tools`` via ``response.create``
   with ``generate: false`` before the first decision turn.
2. Chains subsequent planning turns via ``previous_response_id`` + a stable per-episode
   ``prompt_cache_key`` (``store: false``) with matching ``function_call_output`` items.
3. Handles checkpoint turns cleanly on the same socket without breaking pending main-chain
   ``call_id`` invariants, transparently recovers once from disconnects or expired
   ``previous_response_id`` chains, and records ``api_XXXX.json`` + exact ``USAGE_FIELDS``.
"""
from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping, Sequence
import inspect
import json
from pathlib import Path
import re
import time
from typing import Any
from urllib.parse import urlsplit
from uuid import uuid4

from ..artifacts import write_json
from ..contracts import RetryablePolicyError, RolloutLimit
from . import USAGE_FIELDS, compatible_tool_definition, normalize_usage
from .prompts import SYSTEM, prepare_decision_inputs

DEFAULT_RESPONSES_WS_URL = "wss://api.openai.com/v1/responses"
MAX_RESPONSE_BYTES = 16 * 1024 * 1024
_LOG_TEXT_LIMIT = 4000
_REASONING_EFFORTS = frozenset({"none", "low", "medium", "high", "xhigh", "max"})
_QUOTA_RE = re.compile(
    r"(?:insufficient_quota|billing_hard_limit|monthly quota has been exhausted|\d+[- ]month quota has been exhausted)",
    re.I,
)
_STALE_CHAIN_RE = re.compile(
    r"(?:previous_response_not_found|previous_response_id|response.*not[_\s]+found|invalid_previous_response)",
    re.I,
)
_RETRYABLE_ERROR_CODES = frozenset({
    "rate_limit_exceeded",
    "server_error",
    "overloaded",
    "service_unavailable",
    "timeout",
    "internal_error",
})


class _StaleChainError(RuntimeError):
    """Server rejected previous_response_id (expired or unknown)."""


class _ResponsesServerError(RuntimeError):
    """Structured error returned over the Responses WebSocket."""

    def __init__(self, reason: str, *, retryable: bool, metadata: dict[str, Any] | None = None):
        super().__init__(reason)
        self.reason = reason
        self.retryable = retryable
        self.metadata = metadata or {}


class _WsAdapter:
    """Unified async JSON wrapper accepting either async or sync WebSocket test doubles."""

    def __init__(self, ws: Any) -> None:
        self._ws = ws

    async def send_json(self, payload: Mapping[str, Any]) -> None:
        if hasattr(self._ws, "send_json"):
            res = self._ws.send_json(payload)
        else:
            raw = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            res = self._ws.send(raw)
        if inspect.isawaitable(res):
            await res

    async def recv_json(self) -> dict[str, Any]:
        if hasattr(self._ws, "recv_json"):
            res = self._ws.recv_json()
            if inspect.isawaitable(res):
                res = await res
            if not isinstance(res, dict):
                raise ValueError("WebSocket recv_json did not return a JSON object")
            return res
        res = self._ws.recv()
        if inspect.isawaitable(res):
            res = await res
        if isinstance(res, bytes):
            if len(res) > MAX_RESPONSE_BYTES:
                raise RolloutLimit("api_response_too_large")
            res = res.decode("utf-8", errors="replace")
        elif isinstance(res, str) and len(res.encode("utf-8")) > MAX_RESPONSE_BYTES:
            raise RolloutLimit("api_response_too_large")
        if isinstance(res, dict):
            return res
        doc = json.loads(res)
        if not isinstance(doc, dict):
            raise ValueError("WebSocket event did not decode to a JSON object")
        return doc

    async def close(self) -> None:
        close_fn = getattr(self._ws, "close", None)
        if callable(close_fn):
            res = close_fn()
            if inspect.isawaitable(res):
                await res


def _normalize_ws_url(base_url: str) -> str:
    if not isinstance(base_url, str) or not base_url.strip():
        raise ValueError("ResponsesWSPolicy base_url must be a nonempty WSS or HTTPS endpoint")
    parsed = urlsplit(base_url)
    if (
        parsed.scheme not in {"wss", "https"}
        or not parsed.hostname
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("ResponsesWSPolicy base_url must be a WSS or HTTPS endpoint without credentials, query or fragment")
    path = parsed.path.rstrip("/")
    stripped = base_url.rstrip("/")
    if parsed.scheme == "https":
        stripped = "wss://" + stripped[len("https://"):]
    if not path:
        return stripped + "/v1/responses"
    if path.endswith("/v1"):
        return stripped + "/responses"
    return stripped


def _responses_tools(tools: Sequence[Any]) -> list[dict[str, Any]]:
    out = []
    for tool in tools:
        defn = compatible_tool_definition(tool)
        out.append({
            "type": "function",
            "name": defn["name"],
            "description": defn.get("description", ""),
            "parameters": dict(defn.get("input_schema") or {"type": "object", "properties": {}}),
            "strict": False,
        })
    return out


def _tools_signature(tools_payload: Sequence[Mapping[str, Any]]) -> str:
    return json.dumps(tools_payload, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _user_message_item(context: Mapping[str, Any], images: Sequence[Any]) -> dict[str, Any]:
    content: list[dict[str, Any]] = [
        {
            "type": "input_text",
            "text": json.dumps(context, ensure_ascii=False, allow_nan=False, separators=(",", ":")),
        }
    ]
    for picture in images:
        content.append({"type": "input_text", "text": picture.name})
        content.append({
            "type": "input_image",
            "image_url": f"data:image/jpeg;base64,{picture.base64_jpeg}",
        })
    return {"role": "user", "content": content}


def _match_function_call_outputs(
    pending_calls: Sequence[tuple[str, str]], context: Mapping[str, Any]
) -> list[dict[str, Any]]:
    if not pending_calls:
        return []
    rows: list[dict[str, Any]] = []
    q_rows = context.get("query_results") if isinstance(context, Mapping) else None
    if isinstance(q_rows, list) and q_rows:
        rows = [r for r in q_rows if isinstance(r, dict)]
    else:
        recent = context.get("recent_decisions") if isinstance(context, Mapping) else None
        if isinstance(recent, list) and recent:
            valid = [r for r in recent if isinstance(r, dict)]
            if valid:
                last_req = valid[-1].get("request")
                if last_req is not None:
                    rows = [r for r in valid if r.get("request") == last_req]
                else:
                    rows = valid[-len(pending_calls):]
    outputs: list[dict[str, Any]] = []
    used: set[int] = set()
    for idx, (call_id, tool_name) in enumerate(pending_calls):
        matched = None
        for r_idx, row in enumerate(rows):
            if r_idx in used:
                continue
            if row.get("call_index") == idx and row.get("tool") == tool_name:
                matched = row
                used.add(r_idx)
                break
        if matched is None:
            for r_idx, row in enumerate(rows):
                if r_idx in used:
                    continue
                if row.get("tool") == tool_name:
                    matched = row
                    used.add(r_idx)
                    break
        payload_obj = (
            matched["result"]
            if isinstance(matched, dict) and "result" in matched
            else {"status": "ok", "tool": tool_name}
        )
        outputs.append({
            "type": "function_call_output",
            "call_id": call_id,
            "output": json.dumps(payload_obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"), default=str),
        })
    return outputs


def _parse_function_call(item: Any) -> tuple[str, str, str | None] | None:
    if not isinstance(item, Mapping) or item.get("type") != "function_call":
        return None
    call_id = str(item.get("call_id") or item.get("id") or "")
    name = str(item.get("name") or "")
    if not call_id or not name:
        return None
    if item.get("status") == "incomplete":
        return call_id, name, None
    raw_args = item.get("arguments")
    if isinstance(raw_args, Mapping):
        return call_id, name, json.dumps(raw_args, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    if raw_args is None:
        return call_id, name, "{}"
    return call_id, name, str(raw_args)


def _extract_output_texts(output_items: Any) -> list[str]:
    texts: list[str] = []
    if not isinstance(output_items, list):
        return texts
    for item in output_items:
        if not isinstance(item, Mapping) or item.get("type") != "message":
            continue
        content = item.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if isinstance(part, Mapping) and part.get("type") in {"output_text", "text"}:
                txt = part.get("text")
                if isinstance(txt, str) and txt.strip():
                    texts.append(txt.strip())
    return texts


def _is_transport_disconnect(exc: BaseException) -> bool:
    if isinstance(exc, (OSError, EOFError, ConnectionError)):
        return True
    name = type(exc).__name__
    mod = type(exc).__module__ or ""
    return mod.startswith("websockets") and ("ConnectionClosed" in name or "InvalidStatus" in name or "ProtocolError" in name)


def _redact(text: str, secret: str) -> str:
    if secret and secret in text:
        return text.replace(secret, "[REDACTED]")
    return text


class ResponsesWSPolicy:
    """Persistent OpenAI Responses API WebSocket policy conforming to Maniverse_Rollout Policy."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        base_url: str = DEFAULT_RESPONSES_WS_URL,
        output: Path,
        request_seconds: float,
        output_tokens: int,
        system_prompt: str | None = None,
        reasoning_effort: str | None = None,
        prewarm: bool = True,
        max_reconnects: int = 1,
        prompt_cache_key: str | None = None,
        ws_factory: Callable[..., Any] | None = None,
        connect_timeout_s: float = 15.0,
    ) -> None:
        self.url = _normalize_ws_url(base_url)
        if reasoning_effort is not None and reasoning_effort not in _REASONING_EFFORTS:
            raise ValueError(f"reasoning_effort must be one of {sorted(_REASONING_EFFORTS)} or None")
        if type(prewarm) is not bool:
            raise ValueError("prewarm must be boolean")
        if type(max_reconnects) is not int or max_reconnects < 0:
            raise ValueError("max_reconnects must be a nonnegative integer")
        self.key = api_key
        self.model = model
        self.output = Path(output)
        self.request_seconds = request_seconds
        self.output_tokens = output_tokens
        self.system_prompt = system_prompt or SYSTEM
        self.reasoning_effort = reasoning_effort
        self.prewarm = prewarm
        self.max_reconnects = max_reconnects
        self.prompt_cache_key = prompt_cache_key or f"maniverse-ws-{uuid4().hex[:12]}"
        self._ws_factory = ws_factory
        self.connect_timeout_s = connect_timeout_s

        self.calls = 0
        self.unknown_usage = 0
        self.tokens = dict.fromkeys(USAGE_FIELDS, 0)

        self._loop: asyncio.AbstractEventLoop | None = None
        self._ws: _WsAdapter | None = None
        self._prev_response_id: str | None = None
        self._pending_calls: list[tuple[str, str]] = []
        self._warmed = False
        self._chain_system: str | None = None
        self._chain_tools_sig: str | None = None
        self._closed = False

    @property
    def usage(self) -> dict[str, Any]:
        return {
            "api_calls": self.calls,
            "tokens": dict(self.tokens),
            "reported_tokens": sum(self.tokens.values()),
            "unknown_usage_calls": self.unknown_usage,
        }

    def _ensure_loop(self) -> asyncio.AbstractEventLoop:
        if self._loop is None or self._loop.is_closed():
            self._loop = asyncio.new_event_loop()
        return self._loop

    def _reset_chain(self) -> None:
        self._prev_response_id = None
        self._pending_calls.clear()
        self._warmed = False
        self._chain_system = None
        self._chain_tools_sig = None

    async def _close_socket(self) -> None:
        ws, self._ws = self._ws, None
        if ws is not None:
            try:
                await ws.close()
            except Exception:
                pass

    def close(self) -> None:
        self._closed = True
        self._reset_chain()
        loop = self._loop
        self._loop = None
        if loop is not None and not loop.is_closed():
            try:
                if self._ws is not None:
                    loop.run_until_complete(self._close_socket())
            except Exception:
                self._ws = None
            finally:
                try:
                    loop.close()
                except Exception:
                    pass
        else:
            self._ws = None

    async def _connect(self, timeout: float) -> _WsAdapter:
        conn_timeout = min(self.connect_timeout_s, max(0.05, timeout))
        headers = {"Authorization": f"Bearer {self.key}"}
        if self._ws_factory is not None:
            params = inspect.signature(self._ws_factory).parameters
            positional = [
                p
                for p in params.values()
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
            has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params.values())
            if has_varargs or len(positional) >= 3:
                raw = self._ws_factory(self.url, headers, conn_timeout)
            elif len(positional) == 2:
                raw = self._ws_factory(self.url, headers)
            elif len(positional) == 1:
                raw = self._ws_factory(self.url)
            else:
                raw = self._ws_factory()
            if inspect.isawaitable(raw):
                raw = await asyncio.wait_for(raw, timeout=conn_timeout)
            return _WsAdapter(raw)

        # Lazy import so module imports cleanly even if websockets is not installed.
        import websockets

        connect_kwargs: dict[str, Any] = {
            "open_timeout": conn_timeout,
            "max_size": MAX_RESPONSE_BYTES,
        }
        sig_params = inspect.signature(websockets.connect).parameters
        if "additional_headers" in sig_params:
            connect_kwargs["additional_headers"] = headers
        elif "extra_headers" in sig_params:
            connect_kwargs["extra_headers"] = headers
        ws = await asyncio.wait_for(websockets.connect(self.url, **connect_kwargs), timeout=conn_timeout)
        return _WsAdapter(ws)

    def _base_request(
        self,
        *,
        instructions: str,
        tools_payload: list[dict[str, Any]],
        previous_response_id: str | None = None,
        generate: bool = True,
        tool_choice: str = "auto",
    ) -> dict[str, Any]:
        req: dict[str, Any] = {
            "type": "response.create",
            "model": self.model,
            "instructions": instructions,
            "tools": tools_payload,
            "tool_choice": tool_choice,
            "store": False,
            "prompt_cache_key": self.prompt_cache_key,
        }
        if not generate:
            req["generate"] = False
        else:
            req["max_output_tokens"] = self.output_tokens
        if self.reasoning_effort is not None:
            req["reasoning"] = {"effort": self.reasoning_effort}
        if previous_response_id:
            req["previous_response_id"] = previous_response_id
        return req

    async def _send_and_collect(
        self,
        ws: _WsAdapter,
        payload: Mapping[str, Any],
        *,
        req_deadline: float,
        had_prev_id: bool,
    ) -> dict[str, Any]:
        rem = req_deadline - time.monotonic()
        if rem <= 0:
            raise TimeoutError("Responses WS request deadline")
        await asyncio.wait_for(ws.send_json(payload), timeout=rem)

        text_parts: list[str] = []
        calls: dict[str, tuple[str, str, str | None]] = {}
        while True:
            rem = req_deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError("Responses WS request deadline")
            event = await asyncio.wait_for(ws.recv_json(), timeout=rem)
            kind = str(event.get("type") or "")
            if kind == "response.output_text.delta":
                delta = event.get("delta")
                if isinstance(delta, str):
                    text_parts.append(delta)
            elif kind == "response.output_item.done":
                parsed = _parse_function_call(event.get("item"))
                if parsed is not None:
                    calls.setdefault(parsed[0], parsed)
            elif kind in ("response.completed", "response.incomplete"):
                resp = event.get("response") if isinstance(event.get("response"), Mapping) else {}
                output_items = resp.get("output") or ()
                for item in output_items:
                    parsed = _parse_function_call(item)
                    if parsed is not None:
                        calls.setdefault(parsed[0], parsed)
                if not text_parts:
                    text_parts.extend(_extract_output_texts(output_items))
                raw_usage = dict(resp["usage"]) if isinstance(resp.get("usage"), Mapping) else None
                status = str(resp.get("status") or ("incomplete" if kind == "response.incomplete" else "completed"))
                return {
                    "event_type": kind,
                    "response_id": resp.get("id"),
                    "model": resp.get("model"),
                    "status": status,
                    "text": "".join(text_parts).strip(),
                    "calls": list(calls.values()),
                    "usage": raw_usage,
                }
            elif kind in ("error", "response.failed"):
                err = event.get("error") or (
                    (event.get("response") or {}).get("error")
                    if isinstance(event.get("response"), Mapping)
                    else None
                ) or event
                err_code = str(err.get("code") or err.get("type") or "") if isinstance(err, Mapping) else ""
                err_msg = str(err.get("message") or err) if isinstance(err, Mapping) else str(err)
                combined = f"{err_code} {err_msg}"
                if had_prev_id and _STALE_CHAIN_RE.search(combined):
                    raise _StaleChainError(_redact(combined, self.key))
                metadata: dict[str, Any] = {}
                if err_code and len(err_code) <= 128 and self.key not in err_code and all(c.isalnum() or c in "-_." for c in err_code):
                    metadata["code"] = err_code
                if _QUOTA_RE.search(combined):
                    raise _ResponsesServerError("api_quota_exhausted", retryable=False, metadata=metadata)
                status_code = err.get("status") if isinstance(err, Mapping) else None
                is_retryable = (
                    err_code.lower() in _RETRYABLE_ERROR_CODES
                    or status_code in {408, 429, 500, 502, 503, 504}
                )
                reason = f"api_ws_{err_code}" if err_code and all(c.isalnum() or c in "-_" for c in err_code) else "api_ws_error"
                raise _ResponsesServerError(reason, retryable=is_retryable, metadata=metadata)

    async def _ensure_connected_and_warmed(
        self,
        *,
        instructions: str,
        tools_payload: list[dict[str, Any]],
        tools_sig: str,
        is_checkpoint: bool,
        req_deadline: float,
        skip_prewarm: bool = False,
    ) -> _WsAdapter:
        if self._ws is None:
            rem = req_deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError("Responses WS connect deadline")
            self._ws = await self._connect(rem)

        if not is_checkpoint:
            schema_changed = (self._warmed or self._prev_response_id is not None) and (
                instructions != self._chain_system or tools_sig != self._chain_tools_sig
            )
            if schema_changed:
                self._reset_chain()
            if self.prewarm and not self._warmed and not skip_prewarm:
                warm_req = self._base_request(
                    instructions=instructions,
                    tools_payload=tools_payload,
                    previous_response_id=None,
                    generate=False,
                )
                warm_req["input"] = []
                warm_res = await self._send_and_collect(
                    self._ws, warm_req, req_deadline=req_deadline, had_prev_id=False
                )
                self._prev_response_id = warm_res.get("response_id")
                self._warmed = True
                self._chain_system = instructions
                self._chain_tools_sig = tools_sig
        return self._ws

    async def _execute_turn(
        self,
        *,
        instructions: str,
        tools_payload: list[dict[str, Any]],
        tools_sig: str,
        prepared_context: Mapping[str, Any],
        user_item: dict[str, Any],
        is_checkpoint: bool,
        req_deadline: float,
    ) -> dict[str, Any]:
        reconnects_used = 0
        stale_retries = 0
        skip_prewarm = False
        while True:
            try:
                ws = await self._ensure_connected_and_warmed(
                    instructions=instructions,
                    tools_payload=tools_payload,
                    tools_sig=tools_sig,
                    is_checkpoint=is_checkpoint,
                    req_deadline=req_deadline,
                    skip_prewarm=skip_prewarm,
                )
                skip_prewarm = False
                if is_checkpoint:
                    req = self._base_request(
                        instructions=instructions,
                        tools_payload=tools_payload,
                        previous_response_id=None,
                        generate=True,
                    )
                    req["input"] = [user_item]
                    had_prev = False
                else:
                    call_outputs = (
                        _match_function_call_outputs(self._pending_calls, prepared_context)
                        if self._prev_response_id
                        else []
                    )
                    req = self._base_request(
                        instructions=instructions,
                        tools_payload=tools_payload,
                        previous_response_id=self._prev_response_id,
                        generate=True,
                    )
                    req["input"] = [*call_outputs, user_item]
                    had_prev = bool(self._prev_response_id)
                return await self._send_and_collect(
                    ws, req, req_deadline=req_deadline, had_prev_id=had_prev
                )
            except _StaleChainError:
                self._reset_chain()
                if stale_retries >= 1 or time.monotonic() >= req_deadline:
                    raise _ResponsesServerError("api_stale_response_chain", retryable=True) from None
                stale_retries += 1
                skip_prewarm = True
                continue
            except Exception as exc:
                if isinstance(exc, (TimeoutError, asyncio.TimeoutError)):
                    await self._close_socket()
                    if not is_checkpoint:
                        self._reset_chain()
                    raise
                if _is_transport_disconnect(exc):
                    await self._close_socket()
                    if not is_checkpoint:
                        self._reset_chain()
                    if reconnects_used < self.max_reconnects and time.monotonic() < req_deadline:
                        reconnects_used += 1
                        continue
                    raise
                raise

    def decide(self, context, images, tools, *, deadline):
        timeout = min(self.request_seconds, deadline - time.monotonic())
        if timeout <= 0:
            raise RolloutLimit("wall_clock_budget")
        tools = tuple(tools)
        prepared = prepare_decision_inputs(context, tools, default_system_prompt=self.system_prompt)
        tools_payload = _responses_tools(tools)
        tools_sig = _tools_signature(tools_payload)
        user_item = _user_message_item(prepared.context, images)

        timeout = min(self.request_seconds, deadline - time.monotonic())
        if timeout <= 0:
            raise RolloutLimit("wall_clock_budget")

        self.calls += 1
        self.unknown_usage += 1
        api_path = self.output / f"api_{self.calls:04d}.json"
        write_json(
            api_path,
            {
                "status": "started",
                "provider": "openai_responses_ws",
                "model": self.model,
                "requested_model": self.model,
                "mode": "checkpoint" if prepared.is_checkpoint else "plan",
            },
        )
        started = time.monotonic()
        req_deadline = started + timeout
        loop = self._ensure_loop()

        try:
            result = loop.run_until_complete(
                self._execute_turn(
                    instructions=prepared.system,
                    tools_payload=tools_payload,
                    tools_sig=tools_sig,
                    prepared_context=prepared.context,
                    user_item=user_item,
                    is_checkpoint=prepared.is_checkpoint,
                    req_deadline=req_deadline,
                )
            )
        except (TimeoutError, asyncio.TimeoutError):
            write_json(
                api_path,
                {
                    "status": "api_request_timeout",
                    "provider": "openai_responses_ws",
                    "requested_model": self.model,
                    "seconds": time.monotonic() - started,
                },
            )
            raise RetryablePolicyError("api_request_timeout") from None
        except _ResponsesServerError as err:
            write_json(
                api_path,
                {
                    "status": err.reason,
                    "provider": "openai_responses_ws",
                    "requested_model": self.model,
                    "seconds": time.monotonic() - started,
                    **err.metadata,
                },
            )
            if err.retryable:
                raise RetryablePolicyError(err.reason) from None
            raise RolloutLimit(err.reason) from None
        except RolloutLimit as err:
            write_json(
                api_path,
                {
                    "status": str(err),
                    "provider": "openai_responses_ws",
                    "requested_model": self.model,
                    "seconds": time.monotonic() - started,
                },
            )
            raise
        except ValueError:
            write_json(
                api_path,
                {
                    "status": "api_invalid_response",
                    "provider": "openai_responses_ws",
                    "requested_model": self.model,
                    "seconds": time.monotonic() - started,
                },
            )
            raise RetryablePolicyError("api_invalid_response") from None
        except Exception as err:
            reason = "api_transport_error" if _is_transport_disconnect(err) else "api_transport_error"
            write_json(
                api_path,
                {
                    "status": reason,
                    "provider": "openai_responses_ws",
                    "requested_model": self.model,
                    "seconds": time.monotonic() - started,
                },
            )
            raise RetryablePolicyError(reason) from None

        raw_usage = result.get("usage")
        norm_usage = normalize_usage(raw_usage)
        if norm_usage is not None:
            for key in USAGE_FIELDS:
                self.tokens[key] += norm_usage[key]
            self.unknown_usage -= 1

        raw_calls: list[tuple[str, str, str | None]] = result["calls"]
        tool_names = [name for _, name, _ in raw_calls]
        assistant_text = _redact(result.get("text") or "", self.key)[:_LOG_TEXT_LIMIT]
        log_record: dict[str, Any] = {
            "status": "response",
            "provider": "openai_responses_ws",
            "mode": "checkpoint" if prepared.is_checkpoint else "plan",
            "seconds": time.monotonic() - started,
            "requested_model": self.model,
            "model": result.get("model"),
            "response_id": result.get("response_id"),
            "prompt_cache_key": self.prompt_cache_key,
            "response_status": result.get("status"),
            "usage": norm_usage if norm_usage is not None else raw_usage,
            "tool_names": tool_names,
        }
        if isinstance(raw_usage, Mapping):
            out_details = raw_usage.get("output_tokens_details")
            if isinstance(out_details, Mapping) and isinstance(out_details.get("reasoning_tokens"), int):
                log_record["reasoning_output_tokens"] = out_details["reasoning_tokens"]
        if assistant_text:
            log_record["assistant_text"] = assistant_text
        write_json(api_path, log_record)

        if result.get("event_type") == "response.incomplete" or result.get("status") == "incomplete" or any(
            raw_args is None for _, _, raw_args in raw_calls
        ):
            raise RetryablePolicyError("api_incomplete_response")

        resp_id = result.get("response_id")
        if not prepared.is_checkpoint and isinstance(resp_id, str) and resp_id:
            self._prev_response_id = resp_id
            self._chain_system = prepared.system
            self._chain_tools_sig = tools_sig
            self._pending_calls = [(cid, name) for cid, name, _ in raw_calls]

        if not raw_calls:
            return [(None, {"error": "Each tool call needs a name and an object input."})]

        parsed_calls: list[tuple[str | None, dict[str, Any]]] = []
        for _, name, raw_args in raw_calls:
            try:
                args = json.loads(raw_args) if raw_args and raw_args.strip() else {}
            except ValueError:
                return [(None, {"error": "Each tool call needs a name and an object input."})]
            if not isinstance(args, dict):
                return [(None, {"error": "Each tool call needs a name and an object input."})]
            parsed_calls.append((name, args))
        return parsed_calls

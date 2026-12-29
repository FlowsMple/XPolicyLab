"""Anthropic Messages-compatible HTTP policy provider (Qwen and compatible gateways)."""
from http.client import BadStatusLine, HTTPSConnection, IncompleteRead, RemoteDisconnected
import json
import re
import signal
import ssl
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, HTTPSHandler, Request, build_opener
from urllib.response import addinfourl

from ..artifacts import write_json
from ..contracts import RetryablePolicyError, RolloutLimit
from . import USAGE_FIELDS, compatible_tool_definition, normalize_usage
from .prompts import SYSTEM, prepare_decision_inputs

DEFAULT_URL = "https://token-plan.maas.qianwenaiapi.com/apps/anthropic"
MAX_RESPONSE_BYTES = 8 * 1024 * 1024
_LOG_TEXT_LIMIT = 4000
_OMITTED_IMAGE_TEXT = "[image omitted from earlier turn]"


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class _PooledResponse:
    """Wrap an HTTPResponse so closing returns a reusable HTTPS connection to the pool."""

    def __init__(self, handler, key, conn, resp):
        self._handler, self._key, self._conn, self._resp = handler, key, conn, resp
        self._closed = False
        self.msg = self.reason = resp.reason
        self.status = self.code = resp.status
        self.headers = resp.headers

    @property
    def closed(self):
        return self._closed

    def readable(self):
        return True

    def read(self, amt=None):
        return self._resp.read(amt)

    def readline(self, limit=-1):
        return self._resp.readline(limit)

    def flush(self):
        return None

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            reusable = (not self._resp.will_close and self._resp.isclosed())
        except Exception:
            reusable = False
        self._resp.close()
        self._handler._release(self._key, self._conn, reusable)

    def __getattr__(self, name):
        return getattr(self._resp, name)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


class KeepAliveHTTPSHandler(HTTPSHandler):
    """Reuse one TLS connection per host across requests while remaining OpenerDirector-compatible."""

    def __init__(self, context=None):
        super().__init__(context=context)
        self._ssl_context = context if context is not None else ssl.create_default_context()
        self._lock = threading.Lock()
        self._pool = {}

    def _acquire(self, host, port, timeout):
        key = (host, port)
        with self._lock:
            conn = self._pool.pop(key, None)
        if conn is not None:
            conn.timeout = timeout
            if conn.sock is not None:
                conn.sock.settimeout(timeout)
            return conn, True
        return HTTPSConnection(host, port, timeout=timeout, context=self._ssl_context), False

    def _release(self, key, conn, reusable):
        if not reusable:
            try:
                conn.close()
            except OSError:
                pass
            return
        with self._lock:
            previous = self._pool.get(key)
            self._pool[key] = conn
        if previous is not None and previous is not conn:
            try:
                previous.close()
            except OSError:
                pass

    def close(self):
        with self._lock:
            conns = list(self._pool.values())
            self._pool.clear()
        for conn in conns:
            try:
                conn.close()
            except OSError:
                pass

    def https_open(self, req):
        if req.has_proxy():
            return super().https_open(req)
        parsed = urlsplit(req.full_url)
        host, port = parsed.hostname, parsed.port or 443
        target = f"{parsed.path or '/'}?{parsed.query}" if parsed.query else (parsed.path or "/")
        headers = {k: v for k, v in req.header_items()}
        headers.setdefault("Host", req.host)
        headers["Connection"] = "keep-alive"
        if req.data is not None and not any(k.lower() == "content-length" for k in headers):
            headers["Content-Length"] = str(len(req.data))
        timeout = getattr(req, "timeout", None)
        key = (host, port)
        for attempt in range(2):
            conn, reused = self._acquire(host, port, timeout)
            try:
                conn.request(req.get_method(), target, body=req.data, headers=headers)
                resp = conn.getresponse()
                result = addinfourl(_PooledResponse(self, key, conn, resp), resp.headers, req.full_url, resp.status)
                result.msg = resp.reason
                return result
            except (RemoteDisconnected, BadStatusLine, BrokenPipeError, ConnectionResetError):
                try:
                    conn.close()
                except OSError:
                    pass
                if reused and attempt == 0:
                    continue
                raise
            except Exception:
                try:
                    conn.close()
                except OSError:
                    pass
                raise


def _read_bounded(response, limit, req_deadline):
    """Read up to limit+1 bytes while checking the total request deadline."""
    chunks, total = [], 0
    while total <= limit:
        if time.monotonic() >= req_deadline:
            raise TimeoutError("HTTP policy request deadline")
        piece = response.read(min(65536, limit + 1 - total))
        if not piece:
            break
        chunks.append(piece)
        total += len(piece)
    return b"".join(chunks)


def _extract_reasoning_preview(blocks, secret):
    """Capture bounded non-tool text/thinking blocks for offline debugging without leaking credentials."""
    if not isinstance(blocks, list):
        return {}
    texts, thoughts = [], []
    for block in blocks:
        if not isinstance(block, dict):
            continue
        kind = block.get("type")
        if kind == "text" and isinstance(block.get("text"), str) and block["text"].strip():
            texts.append(block["text"].strip())
        elif kind == "thinking" and isinstance(block.get("thinking"), str) and block["thinking"].strip():
            thoughts.append(block["thinking"].strip())
    preview = {}
    for key, parts in (("assistant_text", texts), ("thinking_text", thoughts)):
        if parts:
            joined = "\n".join(parts)
            if secret and secret in joined:
                joined = joined.replace(secret, "[REDACTED]")
            preview[key] = joined[:_LOG_TEXT_LIMIT]
    return preview


def quota_exhaustion(details):
    """Recognize an exhausted billing window without logging raw error text."""
    error = details.get("error", details)
    message = error.get("message") if isinstance(error, dict) else None
    if not isinstance(message, str) or not re.search(
            r"\b(?:monthly|\d+[- ]month) quota has been exhausted\b", message, re.I):
        return None
    reset = re.search(r"\breset at ((?:\d{4}-)?\d{2}-\d{2} \d{2}:\d{2}:\d{2} UTC)\b", message, re.I)
    return {"quota_reset_utc": reset.group(1)} if reset else {}


def _tools_signature(tool_defs):
    return json.dumps(tool_defs, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _prune_user_images(blocks):
    out = []
    for block in blocks:
        if isinstance(block, dict) and block.get("type") == "image":
            out.append({"type": "text", "text": _OMITTED_IMAGE_TEXT})
        else:
            out.append(dict(block))
    return out


def _strip_leading_tool_results(blocks):
    trimmed = [dict(b) for b in blocks if not (isinstance(b, dict) and b.get("type") == "tool_result")]
    if not trimmed:
        return [{"type": "text", "text": "[prior turn context trimmed]"}]
    return trimmed


def _match_tool_results(pending_tool_uses, context):
    """Build Anthropic tool_result blocks matching every pending tool_use id from the prior turn."""
    if not pending_tool_uses:
        return []
    rows = []
    q_rows = context.get("query_results") if isinstance(context, dict) else None
    if isinstance(q_rows, list) and q_rows:
        rows = [r for r in q_rows if isinstance(r, dict)]
    else:
        recent = context.get("recent_decisions") if isinstance(context, dict) else None
        if isinstance(recent, list) and recent:
            valid = [r for r in recent if isinstance(r, dict)]
            if valid:
                last_req = valid[-1].get("request")
                if last_req is not None:
                    rows = [r for r in valid if r.get("request") == last_req]
                else:
                    rows = valid[-len(pending_tool_uses):]
    results = []
    used = set()
    for idx, (call_id, tool_name) in enumerate(pending_tool_uses):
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
        content_str = json.dumps(payload_obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"), default=str)
        results.append({"type": "tool_result", "tool_use_id": call_id, "content": content_str})
    return results


class AnthropicMessagesPolicy:
    """HTTP policy speaking the Anthropic Messages API (stateless by default, optional multi-turn KV caching)."""

    def __init__(self, *, api_key, model, base_url, output, request_seconds, output_tokens,
                 system_prompt=None, prompt_caching=True,
                 multi_turn=False, keep_image_turns=2, max_history_turns=12):
        parsed = urlsplit(base_url)
        if (parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password
                or parsed.query or parsed.fragment):
            raise ValueError("Policy base_url must be an HTTPS endpoint")
        if type(prompt_caching) is not bool and prompt_caching != "full":
            raise ValueError("prompt_caching must be boolean or 'full'")
        if type(multi_turn) is not bool:
            raise ValueError("multi_turn must be boolean")
        if type(keep_image_turns) is not int or keep_image_turns < 1:
            raise ValueError("keep_image_turns must be an integer >= 1")
        if type(max_history_turns) is not int or max_history_turns < 1:
            raise ValueError("max_history_turns must be an integer >= 1")
        self.key = api_key
        self.model = model
        self.url = base_url.rstrip("/") + "/v1/messages"
        self.output = output
        self.request_seconds = request_seconds
        self.output_tokens = output_tokens
        self.system_prompt = system_prompt or SYSTEM
        self.prompt_caching = prompt_caching
        self.multi_turn = multi_turn
        self.keep_image_turns = keep_image_turns
        self.max_history_turns = max_history_turns
        self._https_handler = KeepAliveHTTPSHandler()
        self.opener = build_opener(NoRedirect(), self._https_handler)
        self.calls = 0
        self.unknown_usage = 0
        self.tokens = dict.fromkeys(USAGE_FIELDS, 0)
        self._history = []
        self._pending_tool_uses = []
        self._history_system = None
        self._history_tools_sig = None

    def reset_history(self):
        self._history.clear()
        self._pending_tool_uses.clear()
        self._history_system = None
        self._history_tools_sig = None

    def close(self):
        self._https_handler.close()

    @property
    def usage(self):
        return {"api_calls": self.calls, "tokens": dict(self.tokens),
                "reported_tokens": sum(self.tokens.values()), "unknown_usage_calls": self.unknown_usage}

    def _build_multi_turn_messages(self, obs_content, prepared_context, system_text, tools_sig):
        if self._history and (system_text != self._history_system or tools_sig != self._history_tools_sig):
            self.reset_history()
        while len(self._history) >= self.max_history_turns:
            self._history.pop(0)
        if not self._history:
            self._pending_tool_uses.clear()
        else:
            first_user, first_asst = self._history[0]
            if any(isinstance(b, dict) and b.get("type") == "tool_result" for b in first_user):
                self._history[0] = (_strip_leading_tool_results(first_user), first_asst)

        total_user_turns = len(self._history) + 1
        prune_before = total_user_turns - self.keep_image_turns
        for idx in range(min(prune_before, len(self._history))):
            u_blocks, a_blocks = self._history[idx]
            if any(isinstance(b, dict) and b.get("type") == "image" for b in u_blocks):
                self._history[idx] = (_prune_user_images(u_blocks), a_blocks)

        tool_results = _match_tool_results(self._pending_tool_uses, prepared_context)
        current_user = [*tool_results, *obs_content]

        messages = []
        for u_blocks, a_blocks in self._history:
            messages.append({"role": "user", "content": [dict(b) for b in u_blocks]})
            messages.append({"role": "assistant", "content": [dict(b) for b in a_blocks]})
        messages.append({"role": "user", "content": [dict(b) for b in current_user]})

        if self.prompt_caching and len(messages) >= 2:
            prior_content = messages[-2]["content"]
            for idx in range(len(prior_content) - 1, -1, -1):
                if isinstance(prior_content[idx], dict) and prior_content[idx].get("type") not in {"thinking", "redacted_thinking"}:
                    prior_content[idx] = {**prior_content[idx], "cache_control": {"type": "ephemeral"}}
                    break
        return current_user, messages

    def _send_request(self, payload, *, deadline, allow_history_reset=False):
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
        timeout = min(self.request_seconds, deadline - time.monotonic())
        if timeout <= 0:
            raise RolloutLimit("wall_clock_budget")
        request = Request(self.url, data=body, headers={
            "Authorization": f"Bearer {self.key}", "Content-Type": "application/json",
            "anthropic-version": "2023-06-01",
        })
        self.calls += 1
        self.unknown_usage += 1
        path = self.output / f"api_{self.calls:04d}.json"
        write_json(path, {"status": "started", "model": self.model, "requested_model": self.model})
        started = time.monotonic()
        req_deadline = started + timeout

        def expire(*_):
            raise TimeoutError("HTTP policy request deadline")

        use_sigalrm = threading.current_thread() is threading.main_thread()
        previous = signal.signal(signal.SIGALRM, expire) if use_sigalrm else None
        try:
            if use_sigalrm:
                signal.setitimer(signal.ITIMER_REAL, timeout)
            try:
                with self.opener.open(request, timeout=timeout) as response:
                    raw = _read_bounded(response, MAX_RESPONSE_BYTES, req_deadline)
            finally:
                if use_sigalrm:
                    signal.setitimer(signal.ITIMER_REAL, 0)
            if len(raw) > MAX_RESPONSE_BYTES:
                raise RolloutLimit("api_response_too_large")
            document = json.loads(raw)
            if not isinstance(document, dict):
                raise RolloutLimit("api_invalid_response")
            usage = normalize_usage(document.get("usage"))
            if usage is not None:
                for key in USAGE_FIELDS:
                    self.tokens[key] += usage[key]
                self.unknown_usage -= 1
            blocks = document.get("content")
            tool_names = [b["name"] for b in blocks if isinstance(b, dict)
                          and b.get("type") == "tool_use" and isinstance(b.get("name"), str)] if isinstance(blocks, list) else []
            write_json(path, {"status": "response", "seconds": time.monotonic() - started,
                              "requested_model": self.model, "model": document.get("model"),
                              "usage": document.get("usage"), "stop_reason": document.get("stop_reason"),
                              "tool_names": tool_names, **_extract_reasoning_preview(blocks, self.key)})
            return document
        except (IncompleteRead, RemoteDisconnected, BadStatusLine, TimeoutError, URLError, OSError, ValueError, RolloutLimit) as error:
            provider = {}
            http_code = None
            if isinstance(error, HTTPError):
                http_code = error.code
                reason = f"api_http_{error.code}"
                try:
                    details = json.loads(error.read(8192))
                    if isinstance(details, dict):
                        exhaustion = quota_exhaustion(details) if error.code == 429 else None
                        if exhaustion is not None:
                            reason = "api_quota_exhausted"
                            provider.update(exhaustion)
                        for key in ("code", "request_id"):
                            value = details.get(key)
                            if (isinstance(value, str) and len(value) <= 128 and self.key not in value
                                    and all(c.isalnum() or c in "-_" for c in value)):
                                provider[key] = value
                except (ValueError, OSError, IncompleteRead, AttributeError):
                    pass
                finally:
                    error.close()
            elif isinstance(error, TimeoutError) or (isinstance(error, URLError) and isinstance(error.reason, TimeoutError)):
                reason = "api_request_timeout"
            elif isinstance(error, RolloutLimit):
                reason = str(error)
            elif isinstance(error, ValueError):
                reason = "api_invalid_response"
            else:
                reason = "api_transport_error"
            if allow_history_reset and http_code in {400, 413}:
                write_json(path, {"status": reason, "requested_model": self.model,
                                  "seconds": time.monotonic() - started, "history_reset_retry": True, **provider})
                return None
            write_json(path, {"status": reason, "requested_model": self.model,
                              "seconds": time.monotonic() - started, **provider})
            if reason == "api_quota_exhausted":
                raise RolloutLimit(reason) from None
            if reason in {"api_request_timeout", "api_transport_error", "api_invalid_response"} or (
                    isinstance(error, HTTPError) and error.code in {408, 429, 500, 502, 503, 504, 529}):
                raise RetryablePolicyError(reason) from None
            raise RolloutLimit(reason) from None
        finally:
            if use_sigalrm:
                signal.signal(signal.SIGALRM, previous)

    def decide(self, context, images, tools, *, deadline):
        timeout = min(self.request_seconds, deadline - time.monotonic())
        if timeout <= 0:
            raise RolloutLimit("wall_clock_budget")
        tools = tuple(tools)
        prepared = prepare_decision_inputs(context, tools, default_system_prompt=self.system_prompt)
        obs_content = [{"type": "text", "text": json.dumps(prepared.context, ensure_ascii=False, allow_nan=False, separators=(",", ":"))}]
        for picture in images:
            obs_content.extend([
                {"type": "text", "text": picture.name},
                {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": picture.base64_jpeg}},
            ])
        raw_tool_defs = [compatible_tool_definition(tool) for tool in tools]
        tools_sig = _tools_signature(raw_tool_defs)
        tool_defs = list(raw_tool_defs)
        if self.prompt_caching and tool_defs:
            tool_defs[-1] = {**tool_defs[-1], "cache_control": {"type": "ephemeral"}}
        system_payload = (
            [{"type": "text", "text": prepared.system, "cache_control": {"type": "ephemeral"}}]
            if self.prompt_caching == "full" else prepared.system
        )

        use_history = self.multi_turn and not prepared.is_checkpoint
        if use_history:
            current_user, messages = self._build_multi_turn_messages(
                obs_content, prepared.context, prepared.system, tools_sig
            )
        else:
            current_user = obs_content
            messages = [{"role": "user", "content": obs_content}]

        payload = {"model": self.model, "max_tokens": self.output_tokens, "stream": False,
                   "system": system_payload, "messages": messages, "tools": tool_defs}
        document = self._send_request(
            payload,
            deadline=deadline,
            allow_history_reset=use_history and len(messages) > 1,
        )
        if document is None:
            # Multi-turn history rejected (e.g. context length / 400): reset and retry statelessly.
            self.reset_history()
            current_user = list(obs_content)
            payload = {"model": self.model, "max_tokens": self.output_tokens, "stream": False,
                       "system": system_payload,
                       "messages": [{"role": "user", "content": [dict(b) for b in current_user]}],
                       "tools": tool_defs}
            document = self._send_request(payload, deadline=deadline, allow_history_reset=False)

        blocks = document.get("content")
        if document.get("stop_reason") in {"max_tokens", "pause_turn"}:
            raise RetryablePolicyError("api_incomplete_response")
        if document.get("stop_reason") not in {"end_turn", "tool_use"}:
            raise RolloutLimit("api_incomplete_response")
        if not isinstance(blocks, list) or not all(isinstance(block, dict) for block in blocks):
            raise RolloutLimit("api_invalid_response")
        calls = [block for block in blocks if block.get("type") == "tool_use"]
        if not calls or any(not isinstance(b.get("input"), dict) or not isinstance(b.get("name"), str) for b in calls):
            return [(None, {"error": "Each tool call needs a name and an object input."})]

        if use_history:
            stored_assistant = []
            next_pending = []
            call_seq = 0
            for block in blocks:
                btype = block.get("type")
                if btype == "text" and isinstance(block.get("text"), str) and block["text"]:
                    stored_assistant.append({"type": "text", "text": block["text"]})
                elif btype == "tool_use":
                    raw_id = block.get("id")
                    call_id = (
                        raw_id
                        if isinstance(raw_id, str) and raw_id.strip()
                        else f"toolu_synth_{self.calls}_{call_seq}"
                    )
                    call_seq += 1
                    stored_assistant.append({
                        "type": "tool_use",
                        "id": call_id,
                        "name": block["name"],
                        "input": block["input"],
                    })
                    next_pending.append((call_id, block["name"]))
            self._history.append((current_user, stored_assistant))
            self._pending_tool_uses = next_pending
            self._history_system = prepared.system
            self._history_tools_sig = tools_sig

        return [(b["name"], b["input"]) for b in calls]


Qwen = AnthropicMessagesPolicy

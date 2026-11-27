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


class AnthropicMessagesPolicy:
    """Stateless per-decision HTTP policy speaking the Anthropic Messages API."""

    def __init__(self, *, api_key, model, base_url, output, request_seconds, output_tokens,
                 system_prompt=None, prompt_caching=True):
        parsed = urlsplit(base_url)
        if (parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password
                or parsed.query or parsed.fragment):
            raise ValueError("Policy base_url must be an HTTPS endpoint")
        if type(prompt_caching) is not bool and prompt_caching != "full":
            raise ValueError("prompt_caching must be boolean or 'full'")
        self.key = api_key
        self.model = model
        self.url = base_url.rstrip("/") + "/v1/messages"
        self.output = output
        self.request_seconds = request_seconds
        self.output_tokens = output_tokens
        self.system_prompt = system_prompt or SYSTEM
        self.prompt_caching = prompt_caching
        self._https_handler = KeepAliveHTTPSHandler()
        self.opener = build_opener(NoRedirect(), self._https_handler)
        self.calls = 0
        self.unknown_usage = 0
        self.tokens = dict.fromkeys(USAGE_FIELDS, 0)

    def close(self):
        self._https_handler.close()

    @property
    def usage(self):
        return {"api_calls": self.calls, "tokens": dict(self.tokens),
                "reported_tokens": sum(self.tokens.values()), "unknown_usage_calls": self.unknown_usage}

    def decide(self, context, images, tools, *, deadline):
        timeout = min(self.request_seconds, deadline - time.monotonic())
        if timeout <= 0:
            raise RolloutLimit("wall_clock_budget")
        tools = tuple(tools)
        prepared = prepare_decision_inputs(context, tools, default_system_prompt=self.system_prompt)
        content = [{"type": "text", "text": json.dumps(prepared.context, ensure_ascii=False, allow_nan=False, separators=(",", ":"))}]
        for picture in images:
            content.extend([
                {"type": "text", "text": picture.name},
                {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": picture.base64_jpeg}},
            ])
        tool_defs = [compatible_tool_definition(tool) for tool in tools]
        if self.prompt_caching and tool_defs:
            tool_defs[-1] = {**tool_defs[-1], "cache_control": {"type": "ephemeral"}}
        system_payload = (
            [{"type": "text", "text": prepared.system, "cache_control": {"type": "ephemeral"}}]
            if self.prompt_caching == "full" else prepared.system
        )
        payload = {"model": self.model, "max_tokens": self.output_tokens, "stream": False,
                   "system": system_payload, "messages": [{"role": "user", "content": content}],
                   "tools": tool_defs}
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
        except (IncompleteRead, RemoteDisconnected, BadStatusLine, TimeoutError, URLError, OSError, ValueError, RolloutLimit) as error:
            provider = {}
            if isinstance(error, HTTPError):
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
        return [(b["name"], b["input"]) for b in calls]


Qwen = AnthropicMessagesPolicy

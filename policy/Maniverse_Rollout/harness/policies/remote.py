"""WebSocket RPC Policy proxy bridging an Environment Host to an XPolicyLab PolicyServer."""
from __future__ import annotations

import time
from typing import Any

from ..contracts import RetryablePolicyError, RolloutLimit
from . import USAGE_FIELDS


class RemoteWSPolicy:
    """Implements ``Policy`` by delegating ``decide()`` to an XPolicyLab WS policy server."""

    def __init__(
        self,
        model_client: Any,
        *,
        job: dict[str, Any],
        request_seconds: float | None = None,
    ) -> None:
        self.client = model_client
        self.job = dict(job)
        self.request_seconds = float(request_seconds or job.get("request_seconds", 240))
        self._usage: dict[str, Any] = {
            "api_calls": 0,
            "tokens": dict.fromkeys(USAGE_FIELDS, 0),
            "reported_tokens": 0,
            "unknown_usage_calls": 0,
        }
        self._started = False

    @property
    def usage(self) -> dict[str, Any]:
        return {
            "api_calls": int(self._usage.get("api_calls", 0)),
            "tokens": dict(self._usage.get("tokens", dict.fromkeys(USAGE_FIELDS, 0))),
            "reported_tokens": int(self._usage.get("reported_tokens", 0)),
            "unknown_usage_calls": int(self._usage.get("unknown_usage_calls", 0)),
        }

    def start(self) -> None:
        if self._started:
            return
        reply = self.client.call(func_name="start_harness_session", obs={"job": self.job})
        if isinstance(reply, dict) and isinstance(reply.get("usage"), dict):
            self._usage = reply["usage"]
        self._started = True

    def decide(
        self, context: dict[str, Any], images: Any, tools: Any, *, deadline: float
    ) -> list[tuple[str | None, dict[str, Any]]]:
        remaining = min(self.request_seconds, deadline - time.monotonic())
        if remaining <= 0:
            raise RolloutLimit("wall_clock_budget")
        if not self._started:
            self.start()
        payload = {
            "context": context,
            "images": [
                {"name": str(picture.name), "jpeg_b64": picture.base64_jpeg}
                for picture in (images or ())
            ],
            "tools": [
                {"name": tool.name, "description": tool.description, "schema": tool.schema}
                for tool in (tools or ())
            ],
            "timeout_seconds": float(remaining),
        }
        reply = self.client.call(func_name="harness_decide", obs=payload)
        if not isinstance(reply, dict):
            raise RetryablePolicyError("remote_policy_invalid_reply")
        if isinstance(reply.get("usage"), dict):
            self._usage = reply["usage"]
        error_kind = reply.get("error_kind")
        if error_kind == "retryable":
            raise RetryablePolicyError(str(reply.get("error") or "remote_policy_retryable"))
        if error_kind == "limit":
            raise RolloutLimit(str(reply.get("error") or "remote_policy_limit"))
        raw_calls = reply.get("calls")
        if not isinstance(raw_calls, list):
            return [(None, {"error": "Remote policy returned malformed calls payload."})]
        parsed: list[tuple[str | None, dict[str, Any]]] = []
        for item in raw_calls:
            if isinstance(item, (list, tuple)) and len(item) == 2 and isinstance(item[1], dict):
                parsed.append((item[0] if isinstance(item[0], str) else None, item[1]))
            else:
                return [(None, {"error": "Remote policy returned invalid tool call entry."})]
        return parsed

    def close(self) -> None:
        if not self._started:
            return
        self._started = False
        try:
            self.client.call(func_name="end_harness_session")
        except Exception:
            pass

"""Sandboxed Code-as-Policy ``execute_program`` tool backed by isolated subprocess RPC.

Collapses multiple dependent read/planning queries (and optionally bounded action
sequences when ``allow_actions=True``) into a single LLM decision turn. Every
``tools.<name>(**kwargs)`` call inside the child interpreter crosses a dedicated
newline-delimited JSON RPC pipe back to the host ``Episode``, where it passes the
exact same schema validator, tick-scoped caches, candidate memory, physical
progress tracker, and ``decisions.jsonl`` trace as a direct model tool call.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from typing import Any

from ..contracts import RejectedAction, Tool

PROGRAM_TOOL = "execute_program"
ALWAYS_EXCLUDED_TOOLS = frozenset({
    "end_attempt",
    PROGRAM_TOOL,
    "update_skill",
    "checkpoint_decision",
    "replay_previous_steps",
})
ACTION_TOOL_NAMES = frozenset({"move", "submit_trajectory"})
HEAVY_PLANNING_TOOLS = frozenset({
    "compute_grasp",
    "compute_hand_grasp",
    "propose_hand_grasp",
    "propose_edge_grasp",
    "assess_grasp",
    "plan_pick_and_place",
    "preview_motion",
    "object_move_target",
})

DEFAULT_MAX_CALLS = 24
DEFAULT_MAX_TIMEOUT_S = 120.0
DEFAULT_MAX_HEAVY_TOOL_SECONDS = 25.0
DEFAULT_MAX_HEAVY_TOOL_CALLS = 12
MAX_SOURCE_CHARS = 32768
MAX_STDOUT_CHARS = 8192
MAX_ERROR_CHARS = 2000
MAX_OUTPUT_BYTES = 4096
MAX_LAST_RESULT_BYTES = 2000

_PRIORITY_KEYS = (
    "rejected", "rejection", "error", "status", "feasible", "arrived", "interrupted",
    "reason", "native_tick", "applied_ticks", "result_id", "candidate_id", "grasp_key",
    "placement_id", "recommended_candidate_id", "arm", "label", "candidates", "options",
    "support_proposals", "bounds", "joints", "joint_frames",
)
_SAFE_ENV_KEYS = ("PATH", "LANG", "LC_ALL", "LC_CTYPE", "TZ")


class ProgramToolError(RuntimeError):
    """Raised inside a program when a host tool call is rejected or disallowed."""

    def __init__(self, code: str, report: dict[str, Any] | None = None, message: str | None = None):
        self.code = str(code or "tool_rejected")
        self.report = dict(report) if isinstance(report, dict) else {"rejected": self.code}
        super().__init__(message or f"{self.code}: {self.report}")


@dataclass(frozen=True)
class ProgramToolConfig:
    """Normalized opt-in settings for ``execute_program``."""

    enabled: bool = False
    allow_actions: bool = False
    max_calls: int = DEFAULT_MAX_CALLS
    max_timeout_s: float = DEFAULT_MAX_TIMEOUT_S
    exclude_tools: tuple[str, ...] = ()
    max_heavy_tool_seconds: float | None = DEFAULT_MAX_HEAVY_TOOL_SECONDS
    max_heavy_tool_calls: int | None = DEFAULT_MAX_HEAVY_TOOL_CALLS


def normalize_program_tool_config(raw: Any) -> ProgramToolConfig:
    """Normalize ``bool | dict | ProgramToolConfig | None`` into ``ProgramToolConfig``."""
    if raw is None or raw is False:
        return ProgramToolConfig(enabled=False)
    if raw is True:
        return ProgramToolConfig(enabled=True)
    if isinstance(raw, ProgramToolConfig):
        return raw
    if not isinstance(raw, dict):
        raise ValueError("program_tool must be boolean or a configuration mapping")
    enabled = raw.get("enabled", False)
    allow_actions = raw.get("allow_actions", False)
    max_calls = raw.get("max_calls", DEFAULT_MAX_CALLS)
    max_timeout_s = raw.get("max_timeout_s", DEFAULT_MAX_TIMEOUT_S)
    exclude_tools = raw.get("exclude_tools", ())
    raw_heavy_s = raw.get("max_heavy_tool_seconds", DEFAULT_MAX_HEAVY_TOOL_SECONDS)
    raw_heavy_c = raw.get("max_heavy_tool_calls", DEFAULT_MAX_HEAVY_TOOL_CALLS)
    if type(enabled) is not bool:
        raise ValueError("program_tool.enabled must be boolean")
    if type(allow_actions) is not bool:
        raise ValueError("program_tool.allow_actions must be boolean")
    if type(max_calls) is not int or max_calls < 1:
        raise ValueError("program_tool.max_calls must be a positive integer")
    if type(max_timeout_s) not in (int, float) or not math.isfinite(max_timeout_s) or max_timeout_s <= 0:
        raise ValueError("program_tool.max_timeout_s must be a positive finite number")
    if not isinstance(exclude_tools, (list, tuple)) or not all(
        isinstance(name, str) and name.strip() for name in exclude_tools
    ):
        raise ValueError("program_tool.exclude_tools must be a sequence of nonempty tool names")
    if raw_heavy_s is None:
        max_heavy_s: float | None = None
    elif type(raw_heavy_s) in (int, float) and math.isfinite(raw_heavy_s) and raw_heavy_s >= 0:
        max_heavy_s = float(raw_heavy_s) if raw_heavy_s > 0 else None
    else:
        raise ValueError("program_tool.max_heavy_tool_seconds must be a nonnegative finite number or None")
    if raw_heavy_c is None:
        max_heavy_c: int | None = None
    elif type(raw_heavy_c) is int and raw_heavy_c >= 0:
        max_heavy_c = raw_heavy_c if raw_heavy_c > 0 else None
    else:
        raise ValueError("program_tool.max_heavy_tool_calls must be a nonnegative integer or None")
    return ProgramToolConfig(
        enabled=enabled,
        allow_actions=allow_actions,
        max_calls=max_calls,
        max_timeout_s=float(max_timeout_s),
        exclude_tools=tuple(dict.fromkeys(exclude_tools)),
        max_heavy_tool_seconds=max_heavy_s,
        max_heavy_tool_calls=max_heavy_c,
    )


def allowed_program_tools(
    config: ProgramToolConfig | dict[str, Any] | bool | None,
    available_tools: Iterable[str],
    *,
    action_name: str | None = None,
) -> tuple[str, ...]:
    """Return sorted tool names permitted to be invoked from inside ``execute_program``."""
    cfg = normalize_program_tool_config(config)
    blocked = set(ALWAYS_EXCLUDED_TOOLS) | set(cfg.exclude_tools)
    if not cfg.allow_actions:
        blocked.update(ACTION_TOOL_NAMES)
        if action_name:
            blocked.add(action_name)
    return tuple(sorted({name for name in available_tools if isinstance(name, str) and name not in blocked}))


def program_tool_declaration(
    config: ProgramToolConfig | dict[str, Any] | bool | None,
    allowed_tools: Iterable[str],
) -> Tool:
    """Build the JSON-Schema tool declaration for ``execute_program``."""
    cfg = normalize_program_tool_config(config)
    allowed = tuple(sorted({name for name in allowed_tools if isinstance(name, str)}))
    allowed_summary = ", ".join(allowed) if allowed else "(none)"
    action_note = (
        "Bounded actions are permitted when listed."
        if cfg.allow_actions
        else "Read/planning tools only (actions and termination are disallowed)."
    )
    heavy_parts: list[str] = []
    if cfg.max_heavy_tool_calls is not None:
        heavy_parts.append(f"{cfg.max_heavy_tool_calls} heavy planning calls")
    if cfg.max_heavy_tool_seconds is not None:
        heavy_parts.append(f"{cfg.max_heavy_tool_seconds:g}s heavy planning time")
    heavy_note = (
        f" Heavy planning budget ({' / '.join(heavy_parts)}): break early once 1–2 feasible candidates "
        "are found (avoid exhaustive grid sweeps); calls beyond the budget return "
        "`{\"budget_exceeded\": True, \"reason\": \"program_planning_budget_exceeded\", ...}` "
        "so you can immediately return already-found candidates."
        if heavy_parts
        else ""
    )
    description = (
        "Run a short Python program in an isolated subprocess to chain dependent tool calls "
        "in one turn. Call permitted tools as tools.<name>(**kwargs), which returns the tool's "
        "JSON dict result or raises ProgramToolError(code, report) on rejection. "
        f"Permitted tools: {allowed_summary}. {action_note} "
        "Pre-imported helpers: json, math, np (if numpy is installed). "
        "Access returned dict fields defensively via .get(...) and wrap fallible planning calls in "
        "`try: ... except ProgramToolError:` so one rejected query does not abort the program. "
        "Use print() incrementally inside loops for concise stdout (so partial results survive if timeout_s is reached), "
        "break early once 1–2 feasible grasp/IK candidates are found (avoid exhaustive grid sweeps), "
        "and optionally assign a JSON-serializable value to `output`. "
        f"Limits: max {cfg.max_calls} tool calls, max timeout {cfg.max_timeout_s:g}s.{heavy_note} "
        "Submit execute_program alone."
    )
    schema = {
        "type": "object",
        "properties": {
            "source": {
                "type": "string",
                "minLength": 1,
                "maxLength": MAX_SOURCE_CHARS,
                "description": (
                    "Non-empty Python source. `tools`, `ProgramToolError`, `json`, `math`, `np`, "
                    "and `output` (default None) are predefined."
                ),
            },
            "timeout_s": {
                "type": "number",
                "exclusiveMinimum": 0,
                "maximum": float(cfg.max_timeout_s),
                "description": f"Optional execution timeout in seconds (<= {cfg.max_timeout_s:g}).",
            },
        },
        "required": ["source"],
        "additionalProperties": False,
    }
    return Tool(PROGRAM_TOOL, description, schema)


def _minimal_child_env(tmpdir: str) -> dict[str, str]:
    env = {key: os.environ[key] for key in _SAFE_ENV_KEYS if key in os.environ}
    env.setdefault("PATH", "/usr/bin:/bin")
    env.update({
        "HOME": tmpdir,
        "TMPDIR": tmpdir,
        "PYTHONIOENCODING": "utf-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    })
    return env


def _json_size(value: Any) -> int:
    return len(json.dumps(value, ensure_ascii=False, allow_nan=False))


def _bounded_json(value: Any, budget: int) -> Any:
    """Return ``value`` unchanged if it fits within ``budget`` JSON chars, else a compact summary."""
    if value is None:
        return None
    try:
        if _json_size(value) <= budget:
            return value
    except (TypeError, ValueError):
        return _bounded_json(repr(value), budget)
    if isinstance(value, str):
        prefix = value[:max(0, budget - 3)]
        while prefix and _json_size(prefix + "…") > budget:
            prefix = prefix[:len(prefix) // 2]
        return prefix + "…"
    if isinstance(value, list):
        if budget < 96 or not value:
            return {"summary_truncated": True, "count": len(value)}
        return {
            "summary_truncated": True,
            "count": len(value),
            "last": _bounded_json(value[-1], max(32, budget - 48)),
        }
    if isinstance(value, dict):
        result: dict[str, Any] = {"summary_truncated": True}
        ordered = [k for k in _PRIORITY_KEYS if k in value]
        ordered += [k for k in value if k not in _PRIORITY_KEYS]
        for key in ordered:
            if key == "summary_truncated":
                continue
            room = budget - _json_size(result) - _json_size(str(key)) - 6
            if room < 48:
                continue
            cap = min(room, max(160, budget // 3))
            result[str(key)] = _bounded_json(value[key], cap)
        return result
    return "value exceeds summary budget"


def _bound_error_text(error: str | None) -> str | None:
    if error is None:
        return None
    text = str(error).strip()
    if not text:
        return None
    if len(text) <= MAX_ERROR_CHARS:
        return text
    # Keep the tail of tracebacks where the exception type and message live.
    return "...\n" + text[-(MAX_ERROR_CHARS - 4):]


def _write_all(fd: int, data: bytes) -> bool:
    view = memoryview(data)
    written = 0
    while written < len(data):
        try:
            n = os.write(fd, view[written:])
        except (BrokenPipeError, OSError):
            return False
        if n <= 0:
            return False
        written += n
    return True


# Executed inside ``sys.executable -I -c _CHILD_BOOTSTRAP <rpc_in_fd> <rpc_out_fd> <init_path>``.
# Uses dedicated inherited pipe FDs for JSON-RPC while redirecting sys.stdout to structured
# stdout messages, so user print() or raw fd 1/2 output can never corrupt RPC framing.
_CHILD_BOOTSTRAP = r"""
import contextlib
import json
import math
import os
import sys
import threading
import traceback

try:
    import numpy as np
except Exception:
    np = None


class _EarlyStop(BaseException):
    pass


class ProgramToolError(RuntimeError):
    def __init__(self, code, report=None, message=None):
        self.code = str(code or "tool_rejected")
        self.report = dict(report) if isinstance(report, dict) else {"rejected": self.code}
        super().__init__(message or f"{self.code}: {self.report}")


def _to_jsonable(value):
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Non-finite float value is not JSON-serializable")
        return value
    if np is not None:
        if isinstance(value, np.ndarray):
            return _to_jsonable(value.tolist())
        if isinstance(value, np.bool_):
            return bool(value)
        if isinstance(value, np.integer):
            return int(value)
        if isinstance(value, np.floating):
            f = float(value)
            if not math.isfinite(f):
                raise ValueError("Non-finite float value is not JSON-serializable")
            return f
    if isinstance(value, dict):
        return {str(k): _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(v) for v in value]
    raise TypeError(f"Object of type {type(value).__name__} is not JSON-serializable")


def _main():
    rpc_in_fd = int(sys.argv[1])
    rpc_out_fd = int(sys.argv[2])
    init_path = sys.argv[3]
    sys.argv = ["<execute_program>"]

    with open(init_path, "r", encoding="utf-8") as fh:
        init_payload = json.load(fh)
    try:
        os.unlink(init_path)
    except OSError:
        pass

    source = init_payload["source"]
    allowed_tools = frozenset(init_payload["allowed_tools"])
    max_stdout_chars = int(init_payload["max_stdout_chars"])

    rpc_in = os.fdopen(rpc_in_fd, "r", encoding="utf-8", buffering=1)
    rpc_out = os.fdopen(rpc_out_fd, "w", encoding="utf-8", buffering=1)
    rpc_lock = threading.Lock()

    def send(msg):
        with rpc_lock:
            rpc_out.write(json.dumps(msg, ensure_ascii=False, allow_nan=False) + "\n")
            rpc_out.flush()

    class _RpcStdout:
        def __init__(self, limit):
            self._limit = limit + 1024
            self._sent = 0

        def write(self, text):
            if not isinstance(text, str):
                text = str(text)
            if not text:
                return 0
            if self._sent < self._limit:
                chunk = text[:self._limit - self._sent]
                self._sent += len(chunk)
                send({"type": "stdout", "text": chunk})
            return len(text)

        def flush(self):
            pass

        def isatty(self):
            return False

    class _ToolsProxy:
        def __init__(self, allowed):
            self._allowed = allowed
            self._next_id = 0

        def __contains__(self, name):
            return name in self._allowed

        def __dir__(self):
            return sorted(self._allowed)

        def __repr__(self):
            return f"<Tools {sorted(self._allowed)}>"

        def __getattr__(self, name):
            if name.startswith("_"):
                raise AttributeError(name)

            def _invoke(*args, **kwargs):
                if args:
                    report = {
                        "rejected": "bad_arguments",
                        "tool": name,
                        "detail": f"Pass arguments to tools.{name}() as keyword arguments.",
                    }
                    raise ProgramToolError("bad_arguments", report, f"bad_arguments: {report['detail']}")
                try:
                    clean_kwargs = _to_jsonable(kwargs)
                except (TypeError, ValueError) as exc:
                    report = {"rejected": "invalid_arguments", "tool": name, "detail": str(exc)}
                    raise ProgramToolError("invalid_arguments", report, f"invalid_arguments: {exc}") from exc
                with rpc_lock:
                    self._next_id += 1
                    call_id = self._next_id
                    rpc_out.write(
                        json.dumps({"type": "call", "id": call_id, "tool": name, "kwargs": clean_kwargs},
                                   ensure_ascii=False, allow_nan=False) + "\n"
                    )
                    rpc_out.flush()
                    line = rpc_in.readline()
                if not line:
                    raise _EarlyStop()
                reply = json.loads(line)
                if reply.get("stop"):
                    raise _EarlyStop()
                if not reply.get("ok"):
                    raise ProgramToolError(
                        reply.get("code", "tool_rejected"),
                        reply.get("report"),
                        reply.get("message"),
                    )
                return reply.get("result")

            return _invoke

    namespace = {
        "__name__": "__main__",
        "tools": _ToolsProxy(allowed_tools),
        "ProgramToolError": ProgramToolError,
        "json": json,
        "math": math,
        "np": np,
        "output": None,
    }

    def safe_partial_output():
        raw_out = namespace.get("output")
        if raw_out is None:
            return None
        try:
            converted = _to_jsonable(raw_out)
            json.dumps(converted, ensure_ascii=False, allow_nan=False)
            return converted
        except Exception:
            return None

    try:
        with contextlib.redirect_stdout(_RpcStdout(max_stdout_chars)):
            compiled = compile(source, "<execute_program>", "exec")
            exec(compiled, namespace)
        raw_out = namespace.get("output")
        if raw_out is not None:
            try:
                final_output = _to_jsonable(raw_out)
                json.dumps(final_output, ensure_ascii=False, allow_nan=False)
            except (TypeError, ValueError) as exc:
                send({
                    "type": "finished",
                    "status": "failed",
                    "output": None,
                    "error": f"output must be JSON-serializable: {exc}",
                })
                return
        else:
            final_output = None
        send({"type": "finished", "status": "completed", "output": final_output, "error": None})
    except _EarlyStop:
        return
    except SyntaxError:
        send({
            "type": "finished",
            "status": "failed",
            "output": None,
            "error": traceback.format_exc(limit=0).strip(),
        })
    except ProgramToolError as exc:
        send({
            "type": "finished",
            "status": "failed",
            "output": safe_partial_output(),
            "error": f"ProgramToolError({exc.code}): {exc}",
        })
    except SystemExit as exc:
        if exc.code in (None, 0):
            send({
                "type": "finished",
                "status": "completed",
                "output": safe_partial_output(),
                "error": None,
            })
        else:
            send({
                "type": "finished",
                "status": "failed",
                "output": safe_partial_output(),
                "error": f"SystemExit: {exc.code}",
            })
    except BaseException:
        send({
            "type": "finished",
            "status": "failed",
            "output": safe_partial_output(),
            "error": traceback.format_exc().strip(),
        })
    finally:
        for stream in (rpc_out, rpc_in):
            try:
                stream.close()
            except Exception:
                pass


_main()
"""


class ProgramRunner:
    """Execute model-authored Python in an isolated child process with host tool RPC."""

    def __init__(
        self,
        config: ProgramToolConfig | dict[str, Any] | bool,
        allowed_tools: Iterable[str],
        host_call: Callable[[str, dict[str, Any]], dict[str, Any]],
        *,
        should_stop: Callable[[], str | None] | None = None,
        check_running: Callable[[], None] | None = None,
        max_stdout_chars: int = MAX_STDOUT_CHARS,
        python_executable: str | None = None,
    ) -> None:
        self.config = normalize_program_tool_config(config)
        self.allowed_tools = frozenset(allowed_tools)
        self._host_call = host_call
        self._should_stop = should_stop
        self._check_running = check_running
        self.max_stdout_chars = max(256, int(max_stdout_chars))
        self.python_executable = python_executable or sys.executable

    def run(
        self,
        source: str,
        *,
        timeout_s: float | None = None,
        deadline: float | None = None,
    ) -> dict[str, Any]:
        """Run ``source`` and return a concise, bounded execution receipt."""
        if not isinstance(source, str) or not source.strip():
            raise RejectedAction("empty_program_source")
        requested = float(self.config.max_timeout_s) if timeout_s is None else float(timeout_s)
        if not math.isfinite(requested) or requested <= 0:
            raise RejectedAction("invalid_program_timeout", timeout_s=timeout_s)
        capped = min(requested, float(self.config.max_timeout_s))
        now = time.monotonic()
        if deadline is not None:
            remaining_episode = deadline - now
            if remaining_episode <= 0:
                if self._check_running is not None:
                    self._check_running()
                return {
                    "status": "timed_out",
                    "stdout": "",
                    "output": None,
                    "tool_calls": {},
                    "total_tool_calls": 0,
                    "last_result": None,
                    "error": "Episode deadline reached before program started.",
                }
            effective_timeout = min(capped, remaining_episode)
        else:
            effective_timeout = capped
        effective_deadline = now + effective_timeout

        stdout_chunks: list[str] = []
        stdout_len = 0
        stdout_truncated = False
        tool_calls: Counter[str] = Counter()
        total_tool_calls = 0
        heavy_tool_calls = 0
        heavy_tool_seconds = 0.0
        heavy_budget_exceeded = False
        heavy_exceeded_reason: str | None = None
        heavy_short_circuited = 0
        heavy_short_circuit_fuse = max(32, int(self.config.max_calls) * 2)
        last_result: Any = None
        output_value: Any = None
        status = "failed"
        error: str | None = None
        stopped_reason: str | None = None
        finished = False

        with TemporaryDirectory(prefix="maniverse_prog_") as tmpdir:
            init_path = Path(tmpdir) / "init.json"
            init_path.write_text(
                json.dumps({
                    "source": source,
                    "allowed_tools": sorted(self.allowed_tools),
                    "max_stdout_chars": self.max_stdout_chars,
                }, ensure_ascii=False, allow_nan=False),
                encoding="utf-8",
            )
            os.chmod(init_path, 0o600)
            raw_stdout_path = Path(tmpdir) / "raw_stdout.txt"
            raw_stderr_path = Path(tmpdir) / "raw_stderr.txt"

            host_to_child_r = host_to_child_w = -1
            child_to_host_r = child_to_host_w = -1
            proc: subprocess.Popen[bytes] | None = None
            try:
                host_to_child_r, host_to_child_w = os.pipe()
                child_to_host_r, child_to_host_w = os.pipe()
                with raw_stdout_path.open("wb") as raw_out, raw_stderr_path.open("wb") as raw_err:
                    proc = subprocess.Popen(
                        [
                            self.python_executable,
                            "-I",
                            "-c",
                            _CHILD_BOOTSTRAP,
                            str(host_to_child_r),
                            str(child_to_host_w),
                            str(init_path),
                        ],
                        stdin=subprocess.DEVNULL,
                        stdout=raw_out,
                        stderr=raw_err,
                        pass_fds=(host_to_child_r, child_to_host_w),
                        env=_minimal_child_env(tmpdir),
                        cwd=tmpdir,
                        start_new_session=True,
                    )
                os.close(host_to_child_r)
                host_to_child_r = -1
                os.close(child_to_host_w)
                child_to_host_w = -1

                def send_reply(payload: dict[str, Any]) -> None:
                    encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8") + b"\n"
                    _write_all(host_to_child_w, encoded)

                def handle_line(raw_line: bytes) -> None:
                    nonlocal stdout_len, stdout_truncated, total_tool_calls, last_result
                    nonlocal heavy_tool_calls, heavy_tool_seconds, heavy_budget_exceeded
                    nonlocal heavy_exceeded_reason, heavy_short_circuited
                    nonlocal output_value, status, error, stopped_reason, finished
                    if not raw_line.strip():
                        return
                    try:
                        msg = json.loads(raw_line.decode("utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                        status = "failed"
                        error = f"Malformed program RPC message: {exc}"
                        finished = True
                        return
                    if not isinstance(msg, dict):
                        status = "failed"
                        error = "Program RPC message must be a JSON object."
                        finished = True
                        return
                    msg_type = msg.get("type")
                    if msg_type == "stdout":
                        text = msg.get("text")
                        if isinstance(text, str) and text:
                            room = self.max_stdout_chars - stdout_len
                            if room > 0:
                                piece = text[:room]
                                stdout_chunks.append(piece)
                                stdout_len += len(piece)
                            if len(text) > max(0, room):
                                stdout_truncated = True
                        return
                    if msg_type == "finished":
                        status = "completed" if msg.get("status") == "completed" else "failed"
                        output_value = msg.get("output")
                        raw_err_msg = msg.get("error")
                        error = str(raw_err_msg) if raw_err_msg is not None else None
                        finished = True
                        return
                    if msg_type != "call":
                        status = "failed"
                        error = f"Unknown program RPC message type: {msg_type!r}"
                        finished = True
                        return

                    call_id = msg.get("id")
                    tool_name = msg.get("tool")
                    kwargs = msg.get("kwargs")

                    if self._check_running is not None:
                        self._check_running()
                    if time.monotonic() >= effective_deadline:
                        status = "timed_out"
                        error = f"Program exceeded timeout ({effective_timeout:.2f}s)."
                        finished = True
                        send_reply({"type": "reply", "id": call_id, "stop": True})
                        return
                    if self._should_stop is not None:
                        reason = self._should_stop()
                        if reason:
                            status = "completed"
                            stopped_reason = reason
                            error = None
                            finished = True
                            send_reply({"type": "reply", "id": call_id, "stop": True})
                            return
                    if not isinstance(tool_name, str) or tool_name not in self.allowed_tools:
                        report = {
                            "rejected": "disallowed_program_tool",
                            "tool": tool_name,
                            "allowed_tools": sorted(self.allowed_tools),
                        }
                        send_reply({
                            "type": "reply",
                            "id": call_id,
                            "ok": False,
                            "code": "disallowed_program_tool",
                            "report": report,
                            "message": f"Tool {tool_name!r} is not allowed inside execute_program.",
                        })
                        return
                    if total_tool_calls >= self.config.max_calls:
                        report = {
                            "rejected": "program_call_limit",
                            "max_calls": self.config.max_calls,
                            "total_tool_calls": total_tool_calls,
                        }
                        send_reply({
                            "type": "reply",
                            "id": call_id,
                            "ok": False,
                            "code": "program_call_limit",
                            "report": report,
                            "message": f"Program reached max_calls limit ({self.config.max_calls}).",
                        })
                        return
                    if not isinstance(kwargs, dict):
                        report = {"rejected": "invalid_arguments", "tool": tool_name}
                        send_reply({
                            "type": "reply",
                            "id": call_id,
                            "ok": False,
                            "code": "invalid_arguments",
                            "report": report,
                            "message": "Tool arguments must be a JSON object.",
                        })
                        return

                    is_heavy = tool_name in HEAVY_PLANNING_TOOLS
                    if is_heavy:
                        exceeded_reason: str | None = None
                        if (
                            self.config.max_heavy_tool_calls is not None
                            and heavy_tool_calls >= self.config.max_heavy_tool_calls
                        ):
                            exceeded_reason = "heavy_tool_call_limit"
                        elif (
                            self.config.max_heavy_tool_seconds is not None
                            and heavy_tool_seconds >= self.config.max_heavy_tool_seconds
                        ):
                            exceeded_reason = "heavy_tool_time_limit"
                        if exceeded_reason is not None:
                            heavy_budget_exceeded = True
                            if heavy_exceeded_reason is None:
                                heavy_exceeded_reason = exceeded_reason
                            heavy_short_circuited += 1
                            budget_payload = {
                                "feasible": False,
                                "budget_exceeded": True,
                                "reason": "program_planning_budget_exceeded",
                                "exceeded_reason": exceeded_reason,
                                "tool": tool_name,
                                "heavy_tool_calls": heavy_tool_calls,
                                "max_heavy_tool_calls": self.config.max_heavy_tool_calls,
                                "heavy_tool_seconds": round(heavy_tool_seconds, 3),
                                "max_heavy_tool_seconds": self.config.max_heavy_tool_seconds,
                                "hint": (
                                    "Program heavy planning budget reached; stop looping and return "
                                    "any feasible candidates already found."
                                ),
                            }
                            if last_result is None:
                                last_result = budget_payload
                            if heavy_short_circuited > heavy_short_circuit_fuse:
                                send_reply({
                                    "type": "reply",
                                    "id": call_id,
                                    "ok": False,
                                    "code": "program_planning_budget_exceeded",
                                    "report": {**budget_payload, "rejected": "program_planning_budget_exceeded"},
                                    "message": (
                                        "Program repeatedly ignored budget_exceeded in a loop; "
                                        "stopping to preserve partial results."
                                    ),
                                })
                            else:
                                send_reply({"type": "reply", "id": call_id, "ok": True, "result": budget_payload})
                            return

                    call_started = time.monotonic()
                    try:
                        result = self._host_call(tool_name, kwargs)
                    except RejectedAction as exc:
                        if is_heavy:
                            heavy_tool_calls += 1
                            heavy_tool_seconds += max(0.0, time.monotonic() - call_started)
                        report = exc.report()
                        tool_calls[tool_name] += 1
                        total_tool_calls += 1
                        last_result = report
                        code = str(report.get("rejected") or "tool_rejected")
                        if time.monotonic() >= effective_deadline:
                            status = "timed_out"
                            error = f"Program exceeded timeout ({effective_timeout:.2f}s)."
                            finished = True
                            send_reply({"type": "reply", "id": call_id, "stop": True})
                            return
                        send_reply({
                            "type": "reply",
                            "id": call_id,
                            "ok": False,
                            "code": code,
                            "report": report,
                            "message": f"{tool_name} rejected: {code}",
                        })
                        return

                    if is_heavy:
                        heavy_tool_calls += 1
                        heavy_tool_seconds += max(0.0, time.monotonic() - call_started)

                    tool_calls[tool_name] += 1
                    total_tool_calls += 1
                    last_result = result
                    if isinstance(result, dict) and "rejected" in result:
                        code = str(result["rejected"] or "tool_rejected")
                        if time.monotonic() >= effective_deadline:
                            status = "timed_out"
                            error = f"Program exceeded timeout ({effective_timeout:.2f}s)."
                            finished = True
                            send_reply({"type": "reply", "id": call_id, "stop": True})
                            return
                        send_reply({
                            "type": "reply",
                            "id": call_id,
                            "ok": False,
                            "code": code,
                            "report": result,
                            "message": f"{tool_name} rejected: {code}",
                        })
                        return
                    if time.monotonic() >= effective_deadline:
                        status = "timed_out"
                        error = f"Program exceeded timeout ({effective_timeout:.2f}s)."
                        finished = True
                        send_reply({"type": "reply", "id": call_id, "stop": True})
                        return
                    send_reply({"type": "reply", "id": call_id, "ok": True, "result": result})

                buf = bytearray()

                def process_buffered_lines() -> None:
                    while not finished:
                        nl = buf.find(b"\n")
                        if nl == -1:
                            break
                        line = bytes(buf[:nl])
                        del buf[:nl + 1]
                        handle_line(line)

                while not finished:
                    process_buffered_lines()
                    if finished:
                        break
                    if self._check_running is not None:
                        self._check_running()
                    remaining = effective_deadline - time.monotonic()
                    if remaining <= 0:
                        status = "timed_out"
                        error = f"Program exceeded timeout ({effective_timeout:.2f}s)."
                        break
                    ready, _, _ = select.select([child_to_host_r], [], [], min(0.05, remaining))
                    if ready:
                        chunk = os.read(child_to_host_r, 65536)
                        if not chunk:
                            if buf.strip():
                                handle_line(bytes(buf))
                                buf.clear()
                            break
                        buf.extend(chunk)
                    elif proc.poll() is not None:
                        # Drain any bytes left in the pipe after child exit.
                        while True:
                            draining, _, _ = select.select([child_to_host_r], [], [], 0.0)
                            if not draining:
                                break
                            chunk = os.read(child_to_host_r, 65536)
                            if not chunk:
                                break
                            buf.extend(chunk)
                        process_buffered_lines()
                        if not finished and buf.strip():
                            handle_line(bytes(buf))
                            buf.clear()
                        break

                if not finished and status != "timed_out":
                    exitcode = proc.poll()
                    if exitcode is None:
                        try:
                            exitcode = proc.wait(timeout=0.5)
                        except subprocess.TimeoutExpired:
                            exitcode = None
                    stderr_tail = ""
                    try:
                        stderr_tail = raw_stderr_path.read_text(encoding="utf-8", errors="replace").strip()
                    except OSError:
                        pass
                    detail = f"Program exited without a result (exitcode={exitcode})."
                    if stderr_tail:
                        detail = f"{detail}\n{stderr_tail}"
                    status = "failed"
                    error = detail
            finally:
                for fd in (host_to_child_r, host_to_child_w, child_to_host_r, child_to_host_w):
                    if fd >= 0:
                        try:
                            os.close(fd)
                        except OSError:
                            pass
                if proc is not None:
                    # Reap the entire child session so spawned grandchildren cannot leak.
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        if proc.poll() is None:
                            try:
                                proc.kill()
                            except ProcessLookupError:
                                pass
                    except PermissionError:
                        if proc.poll() is None:
                            proc.kill()
                    try:
                        proc.wait(timeout=5.0)
                    except subprocess.TimeoutExpired:
                        try:
                            proc.kill()
                        except OSError:
                            pass
                        proc.wait()

        stdout_text = "".join(stdout_chunks)
        if stdout_truncated:
            stdout_text += "\n...[stdout truncated]"

        receipt: dict[str, Any] = {
            "status": status,
            "stdout": stdout_text,
            "output": _bounded_json(output_value, MAX_OUTPUT_BYTES),
            "tool_calls": dict(tool_calls),
            "total_tool_calls": total_tool_calls,
            "last_result": _bounded_json(last_result, MAX_LAST_RESULT_BYTES),
            "error": _bound_error_text(error),
        }
        if stopped_reason is not None:
            receipt["stopped_reason"] = stopped_reason
        if heavy_tool_calls > 0 or heavy_budget_exceeded:
            budget_summary: dict[str, Any] = {
                "heavy_tool_calls": heavy_tool_calls,
                "max_heavy_tool_calls": self.config.max_heavy_tool_calls,
                "heavy_tool_seconds": round(heavy_tool_seconds, 3),
                "max_heavy_tool_seconds": self.config.max_heavy_tool_seconds,
                "budget_exceeded": heavy_budget_exceeded,
            }
            if heavy_short_circuited:
                budget_summary["short_circuited_calls"] = heavy_short_circuited
            if heavy_exceeded_reason is not None:
                budget_summary["exceeded_reason"] = heavy_exceeded_reason
            receipt["planning_budget"] = budget_summary
        return receipt


def run_program(
    source: str,
    *,
    config: ProgramToolConfig | dict[str, Any] | bool,
    allowed_tools: Iterable[str],
    host_call: Callable[[str, dict[str, Any]], dict[str, Any]],
    timeout_s: float | None = None,
    deadline: float | None = None,
    should_stop: Callable[[], str | None] | None = None,
    check_running: Callable[[], None] | None = None,
    max_stdout_chars: int = MAX_STDOUT_CHARS,
    python_executable: str | None = None,
) -> dict[str, Any]:
    """Convenience entry point constructing a ``ProgramRunner`` for one execution."""
    runner = ProgramRunner(
        config,
        allowed_tools,
        host_call,
        should_stop=should_stop,
        check_running=check_running,
        max_stdout_chars=max_stdout_chars,
        python_executable=python_executable,
    )
    return runner.run(source, timeout_s=timeout_s, deadline=deadline)


__all__ = [
    "ACTION_TOOL_NAMES",
    "ALWAYS_EXCLUDED_TOOLS",
    "DEFAULT_MAX_CALLS",
    "DEFAULT_MAX_HEAVY_TOOL_CALLS",
    "DEFAULT_MAX_HEAVY_TOOL_SECONDS",
    "DEFAULT_MAX_TIMEOUT_S",
    "HEAVY_PLANNING_TOOLS",
    "MAX_ERROR_CHARS",
    "MAX_LAST_RESULT_BYTES",
    "MAX_OUTPUT_BYTES",
    "MAX_SOURCE_CHARS",
    "MAX_STDOUT_CHARS",
    "PROGRAM_TOOL",
    "ProgramRunner",
    "ProgramToolConfig",
    "ProgramToolError",
    "allowed_program_tools",
    "normalize_program_tool_config",
    "program_tool_declaration",
    "run_program",
]

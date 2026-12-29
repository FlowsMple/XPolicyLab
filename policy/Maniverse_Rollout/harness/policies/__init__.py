"""Provider-agnostic policy contract, usage accounting, schema normalization, and factory."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Callable, Protocol

USAGE_FIELDS = (
    "input_tokens",
    "output_tokens",
    "cache_read_input_tokens",
    "cache_creation_input_tokens",
)


class Policy(Protocol):
    @property
    def usage(self) -> dict[str, Any]: ...

    def decide(
        self, context: dict[str, Any], images: Any, tools: Any, *, deadline: float
    ) -> list[tuple[str | None, dict[str, Any]]]: ...


def mock_usage(calls: int) -> dict[str, Any]:
    """Count local decisions against the rollout budget without charging tokens."""
    return {
        "policy": "mock", "remote_api_calls": 0, "api_calls": calls,
        "tokens": dict.fromkeys(USAGE_FIELDS, 0), "reported_tokens": 0, "unknown_usage_calls": 0,
    }


def normalize_usage(raw_usage: Any) -> dict[str, int] | None:
    """Normalize provider token usage dicts onto ``USAGE_FIELDS``."""
    if not isinstance(raw_usage, dict):
        return None
    inp, out = raw_usage.get("input_tokens"), raw_usage.get("output_tokens")
    if type(inp) is not int or inp < 0 or type(out) is not int or out < 0:
        return None
    cache_read = raw_usage.get("cache_read_input_tokens", raw_usage.get("cache_read_tokens"))
    if cache_read is None:
        details = raw_usage.get("input_tokens_details")
        cache_read = details.get("cached_tokens", 0) if isinstance(details, dict) else 0
    cache_create = raw_usage.get("cache_creation_input_tokens", raw_usage.get("cache_creation_tokens", 0))
    if type(cache_read) is not int or cache_read < 0 or type(cache_create) is not int or cache_create < 0:
        return None
    return {
        "input_tokens": inp, "output_tokens": out,
        "cache_read_input_tokens": cache_read, "cache_creation_input_tokens": cache_create,
    }


def recover_usage(output: Path) -> dict[str, Any]:
    """Recover known usage from ``api_*.json`` even when a worker terminated mid-request."""
    rows = [json.loads(path.read_text()) for path in sorted(Path(output).glob("api_*.json"))]
    totals = dict.fromkeys(USAGE_FIELDS, 0)
    unknown = 0
    for row in rows:
        usage = normalize_usage(row.get("usage"))
        if usage is not None:
            for key in totals:
                totals[key] += usage[key]
        else:
            unknown += 1
    return {
        "api_calls": len(rows), "tokens": totals,
        "reported_tokens": sum(totals.values()), "unknown_usage_calls": unknown,
    }


def load_api_key(
    key_file: Path | None, *, env_var: str | None = None,
    default_env: str = "WEDOJO_QWEN_KEY", key_name: str = "qwen",
) -> str:
    """Load an API credential from environment or an optional JSON key file."""
    target_env = env_var or default_env
    key = os.environ.get(target_env)
    if not key and key_file is not None and Path(key_file).is_file():
        data = json.loads(Path(key_file).read_text())
        if isinstance(data, dict):
            key = data.get(target_env) or data.get(key_name) or data.get("qwen")
    if not isinstance(key, str) or not key.strip():
        raise ValueError(f"missing credential ({target_env})")
    return key


def normalize_tool_schema(schema: Any) -> Any:
    """Project JSON Schemas to a cross-provider compatible subset while local validators stay strict."""
    if not isinstance(schema, dict):
        return schema
    out = {key: value for key, value in schema.items() if key not in ("if", "then", "else")}
    values = schema.get("enum")
    if "type" not in schema and isinstance(values, list) and values and all(type(v) is int for v in values):
        out["type"] = "integer"
    for key in ("properties", "patternProperties", "$defs", "dependentSchemas"):
        if key in schema:
            out[key] = {name: normalize_tool_schema(value) for name, value in schema[key].items()}
    for key in ("items", "additionalProperties", "contains", "propertyNames", "not"):
        if key in schema:
            out[key] = normalize_tool_schema(schema[key])
    for key in ("oneOf", "allOf", "anyOf", "prefixItems"):
        if key in schema:
            out[key] = [normalize_tool_schema(branch) for branch in schema[key]]
    return out


def compatible_tool_definition(tool: Any) -> dict[str, Any]:
    """Build a provider-compatible tool definition preserving all declared fields."""
    definition = tool.definition()
    schema = normalize_tool_schema(definition["input_schema"])
    definition["input_schema"] = schema
    branches = schema.get("oneOf", [])
    if (schema.get("type") == "object" and schema.get("properties")
            and any(isinstance(branch, dict) and set(branch) == {"required"} for branch in branches)):
        definition["input_schema"] = {key: value for key, value in schema.items() if key != "oneOf"}
    return definition


PolicyFactory = Callable[[dict[str, Any], Path, Path | None, str | None, int | None], Any]
MockFactory = Callable[[dict[str, Any]], Any]
POLICY_PROVIDERS: dict[str, PolicyFactory] = {}
MOCK_FACTORIES: dict[str, MockFactory] = {}


def register_policy_provider(name: str, factory: PolicyFactory) -> None:
    """Register a policy provider factory for ``build_policy``."""
    POLICY_PROVIDERS[name] = factory


def register_mock_factory(adapter_name: str, factory: MockFactory) -> None:
    """Register an adapter-specific mock policy factory without coupling the harness to adapters."""
    MOCK_FACTORIES[adapter_name] = factory


def _build_antigravity_cli(job, output, key_file, system_prompt, output_tokens):
    del key_file, output_tokens
    from .antigravity import AntigravityCLIPolicy

    return AntigravityCLIPolicy(
        model=job["model"], output=output, request_seconds=job["request_seconds"],
        agy_bin=job.get("agy_bin", "agy"), sandbox=job.get("agy_sandbox", True),
        effort=job.get("agy_effort"), system_prompt=system_prompt,
        persistent=job.get("agy_persistent", True),
        checkpoint_mode=job.get("agy_checkpoint_mode", "inline"),
    )


def _build_anthropic_messages(job, output, key_file, system_prompt, output_tokens):
    from .anthropic import AnthropicMessagesPolicy, DEFAULT_URL

    provider = job.get("provider", "qwen")
    default_env = "WEDOJO_QWEN_KEY" if provider == "qwen" else "ANTHROPIC_API_KEY"
    key_name = "qwen" if provider == "qwen" else "anthropic"
    key = load_api_key(key_file, env_var=job.get("api_key_env"), default_env=default_env, key_name=key_name)
    return AnthropicMessagesPolicy(
        api_key=key, model=job["model"], base_url=job.get("base_url") or DEFAULT_URL,
        output=output, request_seconds=job["request_seconds"],
        output_tokens=output_tokens if output_tokens is not None else job["max_output_tokens"],
        system_prompt=system_prompt, prompt_caching=job.get("prompt_caching", True),
        multi_turn=job.get("multi_turn", False),
        keep_image_turns=job.get("keep_image_turns", 2),
        max_history_turns=job.get("max_history_turns", 12),
    )


def _build_openai_responses_ws(job, output, key_file, system_prompt, output_tokens):
    from .responses_ws import DEFAULT_RESPONSES_WS_URL, ResponsesWSPolicy

    key = load_api_key(
        key_file,
        env_var=job.get("api_key_env"),
        default_env="OPENAI_API_KEY",
        key_name="openai",
    )
    return ResponsesWSPolicy(
        api_key=key,
        model=job["model"],
        base_url=job.get("base_url") or DEFAULT_RESPONSES_WS_URL,
        output=output,
        request_seconds=job["request_seconds"],
        output_tokens=output_tokens if output_tokens is not None else job["max_output_tokens"],
        system_prompt=system_prompt,
        reasoning_effort=job.get("reasoning_effort"),
    )


register_policy_provider("antigravity_cli", _build_antigravity_cli)
register_policy_provider("qwen", _build_anthropic_messages)
register_policy_provider("anthropic_compatible", _build_anthropic_messages)
register_policy_provider("openai_responses_ws", _build_openai_responses_ws)


def build_policy(
    job: dict[str, Any], output: Path, key_file: Path | None,
    *, system_prompt: str | None = None, output_tokens: int | None = None,
    mock_factory: MockFactory | None = None,
):
    """Construct the configured rollout, annotation, or postmortem policy."""
    if job.get("mock_qwen") or job.get("mock_policy"):
        if system_prompt is not None:
            raise ValueError("mock rollout has no custom-prompt policy")
        if mock_factory is not None:
            return mock_factory(job)
        adapter_mock = MOCK_FACTORIES.get(str(job.get("adapter") or ""))
        if adapter_mock is not None:
            return adapter_mock(job)
        from .mock import MockNativePolicy
        return MockNativePolicy()

    provider = job.get("provider", "qwen")
    factory = POLICY_PROVIDERS.get(provider)
    if factory is None:
        raise ValueError(f"unsupported policy provider: {provider!r}")
    policy = factory(job, output, key_file, system_prompt, output_tokens)
    if system_prompt is None and job.get("flash_plan") is not None:
        from .flash_replay import FlashReplayPolicy

        return FlashReplayPolicy(job["flash_plan"], policy, output=output)
    return policy

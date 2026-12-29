"""Normalize a deployment and a per-run instruction into a reproducible harness job."""
import json
import math
import os
from pathlib import Path
import re
from urllib.parse import urlsplit

import yaml

# XPolicyLab/policy/Maniverse_Rollout/harness/config.py
POLICY_DIR = Path(__file__).resolve().parents[1]
XPOLICYLAB_ROOT = Path(__file__).resolve().parents[3]


def _default_workspace_root() -> Path:
    env_root = os.environ.get("WEDOJO_ROOT")
    if env_root and env_root.strip():
        return Path(env_root).expanduser().resolve()
    link_file = POLICY_DIR / "wedojo_link.json"
    if link_file.is_file():
        try:
            data = json.loads(link_file.read_text(encoding="utf-8"))
            raw = data.get("wedojo_root") if isinstance(data, dict) else None
            if isinstance(raw, str) and raw.strip():
                return Path(raw).expanduser().resolve()
        except (OSError, ValueError):
            pass
    return XPOLICYLAB_ROOT.parent


ROOT = _default_workspace_root()
NATIVE = "src.Maniverse_Rollout.adapters.robodojo:RoboDojo"
ANNOTATION = "src.Maniverse_Rollout.adapters.grasp_annotation:GraspAnnotation"
PROVIDERS = ("qwen", "anthropic_compatible", "antigravity_cli", "openai_responses_ws")
AGY_CHECKPOINT_MODES = ("inline", "isolated")
AGY_IMAGE_MODES = ("changed", "smart", "head_only", "none")
REASONING_EFFORTS = ("none", "low", "medium", "high", "xhigh", "max")
PROGRAM_TOOL_DEFAULTS = {
    "enabled": False,
    "allow_actions": False,
    "max_calls": 24,
    "max_timeout_s": 120.0,
    "exclude_tools": [],
}
_PROGRAM_TOOL_OPTIONAL_KEYS = ("max_heavy_tool_seconds", "max_heavy_tool_calls")
DEFAULTS = {
    "adapter": NATIVE,
    "options": {},
    "tools": [],
    "provider": "qwen",
    "model": "qwen4-max",
    "base_url": None,
    "api_key_env": None,
    "agy_bin": "agy",
    "agy_sandbox": True,
    "agy_effort": None,
    "agy_persistent": True,
    "agy_checkpoint_mode": "inline",
    "agy_image_mode": "smart",
    "agy_max_session_tokens": 450_000,
    "agy_adaptive_effort": False,
    "multi_turn": False,
    "keep_image_turns": 2,
    "max_history_turns": 12,
    "reasoning_effort": None,
    "seed": 42,
    "max_ticks": 8000,
    "max_api_calls": 96,
    "max_reported_tokens": 48000000,
    "max_output_tokens": 49152,
    "request_seconds": 240,
    "wall_seconds": 3600,
    "api_retries": 2,
    "instruction": None,
    "environment_root": str(ROOT),
    "resource": None,
    "privileged": None,
    "skills_directory": None,
    "memory": True,
    "parallelism": 1,
    "warm_worker": False,
    "program_tool": False,
    "mock_qwen": False,
    "mock_policy": False,
    "prompt_caching": True,
    "postmortem": None,
    "flash_plan": None,
}

POSTMORTEM_DEFAULTS = {
    "max_retries": 1,
    "max_api_calls": 6,
    "max_reported_tokens": 4000000,
    "wall_seconds": 360,
    "max_output_tokens": 4096,
    "review_final_attempt": True,
    "apply_skill_updates": False,
}


def fields(value, allowed, location):
    if not isinstance(value, dict) or set(value) - set(allowed):
        raise ValueError(f"invalid fields in {location}: expected {sorted(allowed)}")
    return value


def directory(base, name):
    path = (base / Path(name).expanduser()).resolve()
    if not path.is_dir():
        raise ValueError(f"directory not found: {path}")
    return str(path)


def validate(values):
    job = DEFAULTS | fields(values, DEFAULTS, "job")
    for name in (
        "max_ticks", "max_api_calls", "max_reported_tokens", "max_output_tokens",
        "request_seconds", "wall_seconds", "parallelism",
        "keep_image_turns", "max_history_turns",
    ):
        if type(job[name]) is not int or job[name] < 1:
            raise ValueError(f"{name} must be a positive integer")
    if type(job["api_retries"]) is not int or job["api_retries"] < 0:
        raise ValueError("api_retries must be a nonnegative integer")
    if type(job["seed"]) is not int or not 0 <= job["seed"] < 2**32:
        raise ValueError("seed must be a nonnegative 32-bit integer")
    for name in ("model", "adapter"):
        if not isinstance(job[name], str) or not job[name].strip():
            raise ValueError(f"expected a nonempty {name}")
    if job["instruction"] is not None and (not isinstance(job["instruction"], str) or not job["instruction"].strip()):
        raise ValueError("instruction must be a nonempty string")
    if not isinstance(job["options"], dict) or type(job["memory"]) is not bool:
        raise ValueError("invalid adapter options or memory setting")
    if job["provider"] not in PROVIDERS:
        raise ValueError(f"provider must be one of {list(PROVIDERS)}")
    if job["base_url"] is not None:
        ws_provider = job["provider"] == "openai_responses_ws"
        allowed_schemes = ("wss", "https") if ws_provider else ("https",)
        scheme_desc = "a WSS or HTTPS" if ws_provider else "an HTTPS"
        if not isinstance(job["base_url"], str) or not job["base_url"].strip():
            raise ValueError(f"base_url must be a nonempty {'WSS or HTTPS' if ws_provider else 'HTTPS'} URL")
        parsed = urlsplit(job["base_url"])
        if (parsed.scheme not in allowed_schemes or not parsed.hostname or parsed.username or parsed.password
                or parsed.query or parsed.fragment):
            raise ValueError(f"base_url must be {scheme_desc} endpoint without credentials, query or fragment")
    if job["api_key_env"] is not None:
        if not isinstance(job["api_key_env"], str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", job["api_key_env"]):
            raise ValueError("api_key_env must be a valid environment variable name")
    if not isinstance(job["agy_bin"], str) or not job["agy_bin"].strip():
        raise ValueError("agy_bin must be a nonempty executable name or path")
    if type(job["agy_sandbox"]) is not bool:
        raise ValueError("agy_sandbox must be boolean")
    if job["agy_effort"] is not None and (not isinstance(job["agy_effort"], str) or not job["agy_effort"].strip()):
        raise ValueError("agy_effort must be a nonempty string")
    if type(job["agy_persistent"]) is not bool:
        raise ValueError("agy_persistent must be boolean")
    if job["agy_checkpoint_mode"] not in AGY_CHECKPOINT_MODES:
        raise ValueError(f"agy_checkpoint_mode must be one of {list(AGY_CHECKPOINT_MODES)}")
    if job["agy_image_mode"] not in AGY_IMAGE_MODES:
        raise ValueError(f"agy_image_mode must be one of {list(AGY_IMAGE_MODES)}")
    if type(job["agy_max_session_tokens"]) is not int or job["agy_max_session_tokens"] < 0:
        raise ValueError("agy_max_session_tokens must be a nonnegative integer")
    if type(job["agy_adaptive_effort"]) is not bool:
        raise ValueError("agy_adaptive_effort must be boolean")
    if type(job["multi_turn"]) is not bool:
        raise ValueError("multi_turn must be boolean")
    if job["reasoning_effort"] is not None and (
        not isinstance(job["reasoning_effort"], str) or job["reasoning_effort"] not in REASONING_EFFORTS
    ):
        raise ValueError(f"reasoning_effort must be one of {list(REASONING_EFFORTS)}")
    if type(job["warm_worker"]) is not bool:
        raise ValueError("warm_worker must be boolean")
    program_tool = job["program_tool"]
    if type(program_tool) is bool:
        if program_tool:
            job["program_tool"] = {**PROGRAM_TOOL_DEFAULTS, "enabled": True, "exclude_tools": []}
    elif isinstance(program_tool, dict):
        pt_defaults = {**PROGRAM_TOOL_DEFAULTS, "exclude_tools": []}
        allowed_pt = (*PROGRAM_TOOL_DEFAULTS, *_PROGRAM_TOOL_OPTIONAL_KEYS)
        pt_settings = pt_defaults | fields(program_tool, allowed_pt, "program_tool")
        if type(pt_settings["enabled"]) is not bool:
            raise ValueError("program_tool.enabled must be boolean")
        if type(pt_settings["allow_actions"]) is not bool:
            raise ValueError("program_tool.allow_actions must be boolean")
        if type(pt_settings["max_calls"]) is not int or pt_settings["max_calls"] < 1:
            raise ValueError("program_tool.max_calls must be a positive integer")
        max_timeout = pt_settings["max_timeout_s"]
        if type(max_timeout) not in (int, float) or not math.isfinite(max_timeout) or max_timeout <= 0:
            raise ValueError("program_tool.max_timeout_s must be a positive finite number")
        pt_settings["max_timeout_s"] = float(max_timeout)
        exclude = pt_settings["exclude_tools"]
        if not isinstance(exclude, list) or not all(isinstance(s, str) and s.strip() for s in exclude):
            raise ValueError("program_tool.exclude_tools must be a list of nonempty tool names")
        if len(set(exclude)) != len(exclude):
            raise ValueError("duplicate tool in program_tool.exclude_tools")
        pt_settings["exclude_tools"] = list(exclude)
        if "max_heavy_tool_seconds" in pt_settings:
            raw_hs = pt_settings["max_heavy_tool_seconds"]
            if raw_hs is not None:
                if type(raw_hs) not in (int, float) or not math.isfinite(raw_hs) or raw_hs < 0:
                    raise ValueError("program_tool.max_heavy_tool_seconds must be a nonnegative finite number or None")
                pt_settings["max_heavy_tool_seconds"] = float(raw_hs)
        if "max_heavy_tool_calls" in pt_settings:
            raw_hc = pt_settings["max_heavy_tool_calls"]
            if raw_hc is not None and (type(raw_hc) is not int or raw_hc < 0):
                raise ValueError("program_tool.max_heavy_tool_calls must be a nonnegative integer or None")
        job["program_tool"] = pt_settings
    else:
        raise ValueError("program_tool must be boolean or a configuration mapping")
    if type(job["mock_qwen"]) is not bool:
        raise ValueError("mock_qwen must be boolean")
    if type(job["mock_policy"]) is not bool:
        raise ValueError("mock_policy must be boolean")
    if job["mock_policy"] or job["mock_qwen"]:
        job["mock_qwen"] = True
        job["mock_policy"] = True
    if type(job["prompt_caching"]) is not bool and job["prompt_caching"] != "full":
        raise ValueError("prompt_caching must be boolean or 'full'")
    if not isinstance(job["tools"], list) or not all(isinstance(s, str) for s in job["tools"]):
        raise ValueError("tools must list read-only capability names")
    if len(set(job["tools"])) != len(job["tools"]):
        raise ValueError("duplicate read tool")
    module, separator, factory = job["adapter"].partition(":")
    if not separator or not factory.isidentifier() or not all(s.isidentifier() for s in module.split(".")):
        raise ValueError("adapter must be a local module:factory")
    if job["resource"] is None:
        job["resource"] = "isaac" if job["adapter"] == NATIVE else "process"
    if job["resource"] not in ("isaac", "process"):
        raise ValueError("resource must be isaac or process")
    if job["resource"] == "isaac" and job["parallelism"] > 2:
        raise ValueError("Isaac SimulationPool supports parallelism 1 or 2")
    if job["adapter"] == NATIVE and job["resource"] != "isaac":
        raise ValueError("the RoboDojo adapter requires the Isaac simulation lease")
    if job["postmortem"] is not None:
        if job["adapter"] != NATIVE or job["parallelism"] != 1:
            raise ValueError("postmortem requires one native RoboDojo worker")
        settings = POSTMORTEM_DEFAULTS | fields(job["postmortem"], POSTMORTEM_DEFAULTS, "postmortem")
        for name, value in settings.items():
            if name in ("review_final_attempt", "apply_skill_updates"):
                if type(value) is not bool:
                    raise ValueError(f"postmortem.{name} must be boolean")
                continue
            minimum = 0 if name == "max_retries" else 1
            if type(value) is not int or value < minimum:
                raise ValueError(f"postmortem.{name} must be an integer >= {minimum}")
        job["postmortem"] = settings
    if job["flash_plan"] is not None:
        from .runtime.symbolic_plan import validate_symbolic_plan

        fp = job["flash_plan"]
        if isinstance(fp, dict):
            validate_symbolic_plan(fp)
        elif isinstance(fp, str) and fp.strip():
            job["flash_plan"] = fp.strip()
        else:
            raise ValueError("flash_plan must be a non-empty file path string or a validated symbolic plan mapping")
    if job["adapter"] == NATIVE and job["privileged"] is None:
        # Legacy JSON jobs included the available camera matrices in their public observation.
        job["options"] = {"public_camera_calibration": True, **job["options"]}
    if job["privileged"] is not None:
        privileges = fields(job["privileged"], ("default", "overrides"), "privileged")
        if type(privileges.get("default", False)) is not bool or not isinstance(privileges.get("overrides", {}), dict):
            raise ValueError("invalid privileged configuration")
        for name, mode in privileges.get("overrides", {}).items():
            if not isinstance(name, str) or (type(mode) is not bool and mode != "if_available"):
                raise ValueError(f"invalid privileged override {name!r}")
        if job["tools"]:
            raise ValueError("choose tools or privileged configuration")
    return job


def load_job(path):
    return validate(json.loads(path.read_text()))


def load_deployment(path, instruction):
    base = path.resolve().parent
    cfg = fields(
        yaml.safe_load(path.read_text()),
        ("environment", "privileged", "policy", "skills", "run", "postmortem"),
        "config",
    )
    env = fields(cfg["environment"], ("root", "adapter", "resource", "options"), "environment")
    policy = fields(
        cfg.get("policy", {}),
        (
            "provider", "model", "base_url", "api_key_env",
            "agy_bin", "agy_sandbox", "agy_effort",
            "agy_persistent", "agy_checkpoint_mode",
            "agy_image_mode", "agy_max_session_tokens", "agy_adaptive_effort",
            "multi_turn", "keep_image_turns", "max_history_turns", "reasoning_effort",
            "program_tool",
            "max_output_tokens", "request_seconds", "api_retries", "memory",
            "mock_qwen", "mock_policy", "prompt_caching", "flash_plan",
        ),
        "policy",
    )
    run = fields(
        cfg.get("run", {}),
        ("seed", "parallelism", "wall_seconds", "max_ticks", "max_api_calls",
         "max_reported_tokens", "output_root", "warm_worker", "program_tool"),
        "run",
    ).copy()
    if "program_tool" in policy and "program_tool" in run:
        raise ValueError("specify program_tool in either policy or run, not both")
    output = (base / Path(run.pop("output_root", ROOT / "data/rollout")).expanduser()).resolve()
    skills = fields(cfg.get("skills", {}), ("directory",), "skills").get("directory")
    privileged_cfg = cfg.get("privileged")
    if privileged_cfg is None:
        privileged_cfg = {"default": True}
    elif isinstance(privileged_cfg, dict) and "default" not in privileged_cfg:
        privileged_cfg = {"default": True, **privileged_cfg}
    job = validate({
        **policy,
        **run,
        "adapter": env.get("adapter", NATIVE),
        "resource": env.get("resource"),
        "options": env.get("options", {}),
        "environment_root": directory(base, env["root"]),
        "privileged": privileged_cfg,
        "instruction": instruction,
        "postmortem": cfg.get("postmortem"),
        "skills_directory": directory(base, skills) if skills is not None else None,
    })
    return job, output

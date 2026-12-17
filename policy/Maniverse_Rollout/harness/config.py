"""Normalize a deployment and a per-run instruction into a reproducible harness job."""
import json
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
PROVIDERS = ("qwen", "anthropic_compatible", "antigravity_cli")
AGY_CHECKPOINT_MODES = ("inline", "isolated")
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
    "agy_fast_sync": False,
    "seed": 42,
    "max_ticks": 8000,
    "max_api_calls": 96,
    "max_reported_tokens": 12000000,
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
    "mock_qwen": False,
    "mock_policy": False,
    "prompt_caching": True,
    "postmortem": None,
}

POSTMORTEM_DEFAULTS = {
    "max_retries": 1,
    "max_api_calls": 6,
    "max_reported_tokens": 250000,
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
        if not isinstance(job["base_url"], str) or not job["base_url"].strip():
            raise ValueError("base_url must be a nonempty HTTPS URL")
        parsed = urlsplit(job["base_url"])
        if (parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password
                or parsed.query or parsed.fragment):
            raise ValueError("base_url must be an HTTPS endpoint without credentials, query or fragment")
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
    if type(job["agy_fast_sync"]) is not bool:
        raise ValueError("agy_fast_sync must be boolean")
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
            "agy_persistent", "agy_checkpoint_mode", "agy_fast_sync",
            "max_output_tokens", "request_seconds", "api_retries", "memory",
            "mock_qwen", "mock_policy", "prompt_caching",
        ),
        "policy",
    )
    run = fields(
        cfg.get("run", {}),
        ("seed", "parallelism", "wall_seconds", "max_ticks", "max_api_calls",
         "max_reported_tokens", "output_root"),
        "run",
    ).copy()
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

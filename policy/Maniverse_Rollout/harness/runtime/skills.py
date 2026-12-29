"""Read task-independent operating notes from the deployment's skill directory."""
from contextlib import contextmanager
import fcntl
from hashlib import sha256
import os
from pathlib import Path

import yaml

from ..contracts import Tool


def _load_agent_instructions() -> str:
    here = Path(__file__).resolve()
    for candidate in (here.parents[2] / "AGENTS.md", here.parents[1] / "AGENTS.md"):
        if candidate.is_file():
            return candidate.read_text(encoding="utf-8").strip()
    return ""


AGENT_INSTRUCTIONS = _load_agent_instructions()


@contextmanager
def skill_directory_lock(directory, *, exclusive):
    """Serialize lesson appends with other writers and package snapshots."""
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
        yield
    finally:
        os.close(fd)


def parse_skill(path, raw):
    lines = raw.decode("utf-8").splitlines()
    if not lines or lines[0] != "---" or "---" not in lines[1:]:
        raise ValueError(f"missing skill metadata in {path}")
    end = lines.index("---", 1)
    try:
        meta = yaml.safe_load("\n".join(lines[1:end]))
    except yaml.YAMLError as error:
        raise ValueError(f"invalid YAML metadata in {path}: {error}") from error
    if not isinstance(meta, dict):
        raise ValueError(f"invalid skill metadata in {path}")
    name, description = meta.get("name"), meta.get("description")
    body = "\n".join(lines[end + 1:]).strip()
    if not all(isinstance(s, str) and s.strip() for s in (name, description, body)):
        raise ValueError(f"invalid skill in {path}")
    return {"name": name, "description": description, "text": body, "sha256": sha256(raw).hexdigest(),
            "file": f"{path.parent.name}/SKILL.md"}


def load_skills(directory):
    skills = {}
    if directory:
        for path in sorted(Path(directory).glob("*/SKILL.md")):
            skill = parse_skill(path, path.read_bytes())
            if skill["name"] in skills:
                raise ValueError(f"duplicate skill in {path}")
            skills[skill["name"]] = skill
    return skills


def applicable_skills(skills, spec, tool_names):
    """Filter out skills whose required robot/environment capabilities are strictly absent."""
    if not skills or spec is None:
        return dict(skills or {})
    action_schema = getattr(getattr(spec, "action", None), "schema", None)
    kind_enum = (
        (action_schema.get("properties") or {}).get("kind", {}).get("enum")
        if isinstance(action_schema, dict)
        else None
    )
    if not isinstance(kind_enum, (list, tuple)) or not kind_enum:
        return dict(skills)
    kinds = {str(k) for k in kind_enum}
    tools = {str(t) for t in (tool_names or ())}
    obs_spec = getattr(spec, "observation", None)
    obs_dict = obs_spec if isinstance(obs_spec, dict) else {}
    filtered = {}
    for name, skill in skills.items():
        if name == "dexterous-hand-manipulation" and "hand" not in kinds and "propose_hand_grasp" not in tools:
            continue
        if name == "navigate-and-dock" and "navigate" not in kinds and "plan_navigation" not in tools:
            continue
        if name == "use-reference-demonstration" and "inspect_reference_video" not in tools and not obs_dict.get("reference_video"):
            continue
        if name == "operate-articulated-link" and "articulate" not in kinds:
            continue
        filtered[name] = skill
    return filtered


def skill_catalog(skills):
    return [{"name": s["name"], "description": s["description"]} for s in skills.values()]


def skill_for_prompt(skill):
    """Keep the lesson and failure ID. Its source report stays in the on-disk note and trace."""
    if not skill or "text" not in skill:
        return skill
    lines = skill["text"].splitlines()
    return {**skill, "text": "\n".join(line for line in lines if not line.startswith("- **失败证据** {"))}


def skill_tool(skills):
    return Tool("read_skill", "Read the operating note selected from available_skills.",
                {"type": "object", "properties": {"name": {"enum": list(skills)}}, "required": ["name"],
                 "additionalProperties": False})

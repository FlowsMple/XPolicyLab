"""Apply evidence-backed skill revisions from a live or recorded rollout."""
import argparse
import json
import os
from pathlib import Path
import stat
import sys
from tempfile import NamedTemporaryFile

from jsonschema import Draft202012Validator

from ..contracts import RejectedAction, Tool
from .skills import load_skills, parse_skill, skill_catalog, skill_directory_lock


LESSON_FIELDS = {"condition": "适用条件", "cause": "原因判断", "correction": "修正动作", "verification": "验证方法"}


def update_skill_tool(skills):
    fields = {"name": {"type": "string", "enum": list(skills)}, "failure_id": {"type": "string", "minLength": 1}}
    fields.update({key: {"type": "string", "minLength": 1, "maxLength": 500, "description": label}
                   for key, label in LESSON_FIELDS.items()})
    return Tool("update_skill", "Append one reusable correction for a recorded failure. Submit this tool alone.",
                {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False})


def failure_evidence(event, row):
    """Use the host's result rows so live and post-run failure IDs agree."""
    if event not in ("result", "group_result") or type(row.get("request")) is not int:
        return None
    result = row.get("result")
    tool = "submit_trajectory" if event == "group_result" else row.get("tool")
    if not isinstance(result, dict) or tool in ("read_skill", "update_skill", "update_memory", "end_attempt"):
        return None
    reason = next((result[k] for k in ("rejected", "interrupted", "failure_reason", "error")
                   if isinstance(result.get(k), str) and result[k].strip()), None)
    if not reason and result.get("feasible") is False:
        rejection = result.get("rejection")
        brief = rejection.get("rejected") if isinstance(rejection, dict) else None
        reason = brief or result.get("reason") or "feasible=false"
    if not reason and (result.get("interrupted") is True or result.get("arrived") is False
                       or result.get("status") in ("failed", "error", "unavailable") or result.get("success") is False):
        reason = result.get("reason") or result.get("status") or "execution did not reach its target"
    if not reason:
        return None
    sub = f"g{row['group']}" if event == "group_result" else f"c{row.get('call_index', 0)}"
    return {"failure_id": f"r{row['request']}.{sub}", "tool": tool, "tick": row["after_tick"],
            "reason": " ".join(str(reason).split())[:500]}


def recorded_failures(run):
    failures = {}
    trace = run / "decisions.jsonl"
    if trace.exists():
        with trace.open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    if line.endswith("\n"):
                        raise
                    break  # A killed worker can leave an incomplete final line.
                evidence = failure_evidence(row.get("event"), row)
                if evidence:
                    failures[evidence["failure_id"]] = evidence
    for filename in ("run.json", "episode.json"):
        path = run / filename
        if path.is_file():
            report = json.loads(path.read_text(encoding="utf-8"))
            if report.get("status") == "running":
                continue
            if (report.get("status") in ("stopped", "failed") or report.get("task_success") is False) and report.get("reason"):
                failures["terminal"] = {"failure_id": "terminal", "tool": filename,
                                        "tick": report.get("acknowledged_ticks", report.get("environment_ticks")),
                                        "reason": " ".join(str(report["reason"]).split())[:500]}
                if report.get("model_outcome") == "blocked" and report.get("model_reason"):
                    failures["terminal"]["model_reason"] = " ".join(str(report["model_reason"]).split())[:500]
            break
    return failures


def apply_skill_update(directory, skills, args, failures, run):
    """Append to the latest on-disk note atomically and refresh this episode's copy."""
    invalid = next(Draft202012Validator(update_skill_tool(skills).schema).iter_errors(args), None)
    if invalid:
        raise RejectedAction("invalid_skill_update", detail=invalid.message[:300])
    evidence = failures.get(args["failure_id"])
    if evidence is None:
        raise RejectedAction("unknown_skill_failure", failure_id=args["failure_id"])
    fields = []
    for key, label in LESSON_FIELDS.items():
        value = args[key].strip()
        if not value or len(value.splitlines()) != 1:
            raise RejectedAction("skill_update_fields_require_one_nonempty_line")
        fields.append(f"- **{label}** {value}")
    lesson = "\n".join(fields)
    name = args["name"]
    root = Path(directory).resolve(strict=True)
    with skill_directory_lock(root, exclusive=True):
        path = root / skills[name]["file"]
        if path.is_symlink() or not path.resolve(strict=True).is_relative_to(root):
            raise RejectedAction("skill_update_outside_library")
        raw = path.read_bytes()
        current = parse_skill(path, raw)
        if current["name"] != name:
            raise RejectedAction("skill_identity_changed")
        before = current["sha256"]
        already_saved = f"\n{lesson}\n- **失败证据** " in "\n" + current["text"]
        if not already_saved:
            source = json.dumps({"run": str(run.resolve()), **evidence}, ensure_ascii=False)
            revision = f"### 失败修订 `{args['failure_id']}`\n\n{lesson}\n- **失败证据** {source}\n"
            updated = raw + (b"\n" if raw.endswith(b"\n") else b"\n\n") + revision.encode()
            temp_path = None
            try:
                with NamedTemporaryFile(dir=path.parent, prefix=".skill-", delete=False) as stream:
                    temp_path = Path(stream.name)
                    os.fchmod(stream.fileno(), stat.S_IMODE(path.stat().st_mode))
                    stream.write(updated)
                os.replace(temp_path, path)
            finally:
                if temp_path is not None:
                    temp_path.unlink(missing_ok=True)
            current = parse_skill(path, updated)
        skills[name] = current
        return {"name": name, "failure_id": args["failure_id"], "status": "already_saved" if already_saved else "updated",
                "previous_sha256": before, "sha256": current["sha256"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Single worker attempt containing job.json")
    parser.add_argument("--update", metavar="JSON", help="Apply an update_skill payload from a file, or - for stdin")
    args = parser.parse_args(argv)
    try:
        run = args.run.resolve(strict=True)
        job = json.loads((run / "job.json").read_text(encoding="utf-8"))
        configured = job.get("skills_directory")
        if not configured:
            raise ValueError("This run has no configured skill library")
        directory = Path(job.get("environment_root") or run) / configured
        skills = load_skills(directory)
        failures = recorded_failures(run)
        if args.update:
            raw = sys.stdin.read() if args.update == "-" else Path(args.update).read_text(encoding="utf-8")
            result = apply_skill_update(directory, skills, json.loads(raw), failures, run)
        else:
            result = {"available_skills": skill_catalog(skills), "skill_failures": list(failures.values())}
    except (OSError, ValueError) as error:
        parser.exit(2, f"{error}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

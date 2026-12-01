"""Record evidence-backed skill failure revisions into the failure experience library."""
import argparse
from datetime import datetime
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat
import sys
from tempfile import NamedTemporaryFile

from jsonschema import Draft202012Validator

from ..contracts import RejectedAction, Tool
from .skills import load_skills, parse_skill, skill_catalog, skill_directory_lock


LESSON_FIELDS = {"condition": "适用条件", "cause": "原因判断", "correction": "修正动作", "verification": "验证方法"}
FAILURE_EXPERIENCES_DIR = "failure_experiences"


def _safe_slug(value):
    return re.sub(r"[^A-Za-z0-9_-]+", "-", str(value)).strip("-") or "failure"


def _format_experience_document(name, target_skill_file, failure_id, lesson, source, recorded_at):
    return (
        "---\n"
        f"skill: {name}\n"
        f"failure_id: {failure_id}\n"
        f"recorded_at: {recorded_at}\n"
        "status: pending_manual_review\n"
        f"target_skill_file: {target_skill_file}\n"
        "---\n\n"
        f"### 失败修订 `{failure_id}`\n\n"
        f"{lesson}\n"
        f"- **失败证据** {source}\n"
    )


def update_skill_tool(skills):
    fields = {"name": {"type": "string", "enum": list(skills)}, "failure_id": {"type": "string", "minLength": 1}}
    fields.update({key: {"type": "string", "minLength": 1, "maxLength": 500, "description": label}
                   for key, label in LESSON_FIELDS.items()})
    return Tool("update_skill",
                "Record one reusable failure-experience note in the failure experience library for later manual "
                "skill review. Does not edit skill files directly. Submit this tool alone.",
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
    """Record a new failure-experience document atomically without mutating SKILL.md."""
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
        experiences_root = root / FAILURE_EXPERIENCES_DIR
        if experiences_root.is_symlink():
            raise RejectedAction("skill_update_outside_library")
        target_dir = experiences_root / path.parent.name
        if target_dir.is_symlink():
            raise RejectedAction("skill_update_outside_library")
        if experiences_root.exists() and not experiences_root.resolve(strict=True).is_relative_to(root):
            raise RejectedAction("skill_update_outside_library")
        if target_dir.exists() and not target_dir.resolve(strict=True).is_relative_to(root):
            raise RejectedAction("skill_update_outside_library")

        lesson_marker = f"\n{lesson}\n- **失败证据** "
        doc_path = None
        experience_sha256 = None
        already_saved = lesson_marker in "\n" + current["text"]
        if not already_saved and target_dir.is_dir():
            for existing_doc in sorted(target_dir.glob("*.md")):
                if existing_doc.is_symlink() or not existing_doc.is_file():
                    continue
                if lesson_marker in "\n" + existing_doc.read_text(encoding="utf-8"):
                    already_saved = True
                    doc_path = existing_doc
                    experience_sha256 = sha256(existing_doc.read_bytes()).hexdigest()
                    break

        if not already_saved:
            target_dir.mkdir(parents=True, exist_ok=True)
            if not target_dir.resolve(strict=True).is_relative_to(root):
                raise RejectedAction("skill_update_outside_library")
            source = json.dumps({"run": str(run.resolve()), **evidence}, ensure_ascii=False)
            now = datetime.now().astimezone()
            recorded_at = now.isoformat(timespec="seconds")
            stamp = now.strftime("%Y%m%d_%H%M%S")
            digest = sha256(f"{lesson}\n{source}".encode("utf-8")).hexdigest()[:8]
            base_stem = f"{stamp}_{_safe_slug(args['failure_id'])}_{digest}"
            doc_path = target_dir / f"{base_stem}.md"
            suffix = 2
            while doc_path.exists():
                doc_path = target_dir / f"{base_stem}_{suffix}.md"
                suffix += 1
            document = _format_experience_document(
                name, current["file"], args["failure_id"], lesson, source, recorded_at
            ).encode("utf-8")
            temp_path = None
            try:
                with NamedTemporaryFile(dir=target_dir, prefix=".experience-", delete=False) as stream:
                    temp_path = Path(stream.name)
                    os.fchmod(stream.fileno(), stat.S_IMODE(path.stat().st_mode))
                    stream.write(document)
                os.replace(temp_path, doc_path)
            finally:
                if temp_path is not None:
                    temp_path.unlink(missing_ok=True)
            experience_sha256 = sha256(document).hexdigest()

        skills[name] = current
        receipt = {
            "name": name,
            "failure_id": args["failure_id"],
            "status": "already_saved" if already_saved else "recorded",
            "skill_modified": False,
            "experience_file": str(doc_path.relative_to(root)) if doc_path is not None else None,
            "previous_sha256": before,
            "sha256": current["sha256"],
        }
        if experience_sha256 is not None:
            receipt["experience_sha256"] = experience_sha256
        return receipt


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

"""Model-facing action groups, derived from the active environment's action schema."""
from jsonschema import Draft202012Validator

from ..contracts import RejectedAction, Tool


CHECKPOINT = Tool("checkpoint_decision", "Review the intermediate observation and the pending group.", {
    "type": "object", "properties": {"decision": {"enum": ["CONTINUE", "REPLAN"]},
        "reason": {"type": "string", "minLength": 2, "maxLength": 500,
                   "description": "State what you observed and how it compares to the first group's expectation."},
        "evidence_path": {"type": "string", "maxLength": 500,
                          "description": "Required for CONTINUE. JSON Pointer to a specific current measurement "
                                         "or image name, for example /execution/arrived or /image_names/0."}},
    "required": ["decision", "reason"], "additionalProperties": False,
})


def checkpoint_verdict(args, context):
    """Require an identifiable current observation before releasing the pending action."""
    if sum(char.isalnum() for char in args["reason"]) < 2:
        return {"decision": "REPLAN", "reason": "The checkpoint did not describe its observed evidence."}
    if args["decision"] == "REPLAN":
        return args
    pointer = args.get("evidence_path", "")
    parts = pointer.split("/")
    if (len(parts) >= 3 and not parts[0] and parts[1] in
            {"observation", "execution", "feedback", "physical_progress", "image_names"}):
        value = context
        for token in parts[1:]:
            key = token.replace("~1", "/").replace("~0", "~")
            if isinstance(value, dict) and key in value:
                value = value[key]
            elif (isinstance(value, list) and key.isascii() and key.isdecimal()
                  and str(int(key)) == key and int(key) < len(value)):
                value = value[int(key)]
            else:
                break
        else:
            if value is not None and not isinstance(value, dict):
                return args
    return {"decision": "REPLAN",
            "reason": "The checkpoint did not identify a current measurement or image supporting CONTINUE."}


def action_group_schema(command, limit, solo_action_schemas):
    group = {"type": "array", "minItems": 1, "maxItems": limit, "items": command}
    if solo_action_schemas:
        group.update({"if": {"contains": {"anyOf": list(solo_action_schemas)}}, "then": {"maxItems": 1}})
    return group


def trajectory_tool(spec, memory):
    solo = getattr(spec, "solo_action_schemas", ())
    commands = action_group_schema(spec.action.schema, 2 if spec.simultaneous_key else 1, solo)
    commands["description"] = spec.action.description
    if spec.simultaneous_key:
        commands["description"] += f" Up to two simultaneous commands with distinct {spec.simultaneous_key} values."
        if solo:
            commands["description"] += " A single-action operation must occupy its own group."
    group = {"type": "object", "properties": {"actions": commands,
             "checkpoint": {"type": "boolean", "description": "Legacy field. Review occurs automatically between groups."},
             "expectation": {"type": "string", "maxLength": 500}}, "required": ["actions"],
             "additionalProperties": False}
    fields = {"groups": {"type": "array", "items": group, "minItems": 1, "maxItems": 2}}
    if memory:
        fields["memory"] = {"type": "string", "maxLength": 4000,
                            "description": "Replace the episode note using the pre-action observation."}
    return Tool("submit_trajectory", "Submit alone. Plan one or two groups from this observation. For two, "
                "provide a visible expectation on the first group only. An automatic review must "
                "approve the fixed second group. A single group may include an expectation to review in the "
                "next observation. Use a single group when later targets need new measurements.",
                {"type": "object", "properties": fields, "required": ["groups"], "additionalProperties": False})


def validate_groups(groups, simultaneous_key, solo_action_schemas=()):
    solo = Draft202012Validator({"anyOf": list(solo_action_schemas)}) if solo_action_schemas else None
    for index, group in enumerate(groups):
        needs_review = len(groups) == 2 and index == 0
        if len(groups) == 2 and bool(group.get("expectation", "").strip()) != needs_review:
            raise RejectedAction("Provide a nonempty observable expectation on the first of two groups only.")
        if len(group["actions"]) > 1:
            ids = [action.get(simultaneous_key) for action in group["actions"]]
            if None in ids or ids[0] == ids[1]:
                raise RejectedAction(f"Simultaneous commands require distinct {simultaneous_key} values.")
            if solo and any(solo.is_valid(action) for action in group["actions"]):
                raise RejectedAction("Single-action operation must occupy its own group.", group=index + 1)

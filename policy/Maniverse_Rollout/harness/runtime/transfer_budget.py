"""Keep checked route costs, native requirements and past observations distinct."""
from collections.abc import Mapping


_GRASP_TOOLS = {'propose_grasp', 'propose_edge_grasp', 'propose_functional_transfer'}
_PICKUP_STAGES = ('pregrasp', 'grasp', 'lift')
_ARM_STAGES = (*_PICKUP_STAGES, 'predelivery', 'delivery')
_LIFT_RECOVERY_STAGES = ('corrected_test_lift', 'support_clearance_lift')
_LIFT_STAGES = ('test_lift', *_LIFT_RECOVERY_STAGES)


def environment_transfer_timing(environment):
    """Query transfer-timing lower bounds through the Environment protocol.

    Environment hosts expose ``transfer_timing() -> dict | None`` so the harness
    never imports or inspects simulator adapter classes directly.
    """
    provider = getattr(environment, 'transfer_timing', None)
    if callable(provider):
        timing = provider()
        return dict(timing) if isinstance(timing, Mapping) else None
    return None


def robodojo_transfer_timing(environment):
    """Backward-compatible alias delegating to ``environment_transfer_timing``."""
    return environment_transfer_timing(environment)


def observed_transfer_timing(actions, report, before_tick, after_tick):
    """Summarize measured overhead and trial-lift recovery as historical evidence."""
    if (not isinstance(report, Mapping) or 'rejected' in report
            or not isinstance(report.get('label'), str) or type(before_tick) is not int
            or type(after_tick) is not int or not 0 <= before_tick < after_tick):
        return None
    operations = [row for row in actions if isinstance(row, Mapping) and row.get('kind') in ('pick', 'place')]
    if len(operations) != 1:
        return None
    operation = operations[0]
    arm, kind = operation.get('arm'), operation['kind']
    complete = 'independent_lift_confirmed' if kind == 'pick' else 'released'
    interrupted = report.get('interrupted')
    slipped = (kind == 'pick' and interrupted == 'object_slip' and report.get('failed_stage') in _LIFT_STAGES
               and report.get(complete) is not True)
    if not isinstance(arm, str) or not (slipped or not interrupted and report.get(complete) is True):
        return None
    if 'label' in operation and operation['label'] != report['label']:
        return None
    stages = report.get('stages')
    if not isinstance(stages, list) or not all(
            isinstance(row, Mapping) and type(row.get('ticks')) is int and row['ticks'] >= 0 for row in stages):
        return None
    if sum(row['ticks'] for row in stages) > after_tick - before_tick:
        return None
    measured = {}
    lift = {}
    for row in stages:
        stage = row.get('stage')
        if stage == 'open_after_retreat':
            stage = 'release'
        if stage in ('close', 'release', 'retreat', 'seek_support'):
            measured[stage] = measured.get(stage, 0) + row['ticks']
        if kind == 'pick' and stage in _LIFT_STAGES:
            lift[stage] = lift.get(stage, 0) + row['ticks']
    required = ('close',) if kind == 'pick' else ('release', 'retreat')
    if not all(measured.get(stage, 0) > 0 for stage in required) or (slipped and not lift.get('test_lift')):
        return None
    recovery = sum(lift.get(stage, 0) for stage in _LIFT_RECOVERY_STAGES)
    attempt = {}
    if slipped or recovery:
        attempt = {'lift_outcome': 'object_slip' if slipped else 'independent_lift_confirmed',
                   'observed_attempt_ticks': after_tick - before_tick,
                   'measured_lift_stage_ticks': lift, 'measured_lift_recovery_ticks': recovery}
        if isinstance(report.get('grasp_key'), str):
            attempt['grasp_key'] = report['grasp_key']
    return {'arm': arm, 'label': report['label'], 'operation': kind, 'after_native_tick': after_tick,
            'measured_stage_ticks': measured, **attempt}


def _transfer_rows(name, result, query, *, pickup_only=False):
    field = 'pickup_only_candidates' if pickup_only else 'candidates'
    if name == 'propose_functional_transfer':
        options = result.get('options')
        groups = options[:4] if isinstance(options, list) else []
        sources = result.get('handover_source_grasps')
        if pickup_only and isinstance(sources, Mapping):
            groups.extend({'arm': arm, field: sources[arm]} for arm in list(sources)[:2])
    else:
        groups = [{field: result.get(field), 'arm': query.get('arm'),
                   'placement': {'placement_id': query.get('placement_id')}}]
    for group in groups:
        if not isinstance(group, Mapping) or not isinstance(group.get(field), list):
            continue
        placement = group.get('placement')
        placement = placement if isinstance(placement, Mapping) else {}
        for row in group[field][:3]:
            if not isinstance(row, Mapping) or not all(isinstance(row.get(key), str) for key in ('candidate_id', 'grasp_key')):
                continue
            stages = row.get('preview_arm_motion_ticks')
            if not isinstance(stages, Mapping) or not all(type(ticks) is int and ticks >= 0 for ticks in stages.values()):
                continue
            if pickup_only and (row.get('pickup_closure_rejection') or row.get('handover_receive')
                                or not all(stages.get(stage, 0) > 0 for stage in _PICKUP_STAGES)):
                continue
            if not pickup_only and 'delivery' not in stages:
                continue
            candidate = {'candidate_id': row['candidate_id'], 'grasp_key': row['grasp_key']}
            for key, value in {'arm': group.get('arm') or row.get('arm'),
                               'placement_id': placement.get('placement_id') or row.get('placement_id'),
                               'placement_index': group.get('placement_index'), 'label': query.get('label') or row.get('label')}.items():
                if value is not None:
                    candidate[key] = value
            stages_to_price = _PICKUP_STAGES if pickup_only else _ARM_STAGES
            yield candidate, {stage: stages[stage] for stage in stages_to_price if stage in stages}


def compare_transfer_budget(name, result, *, remaining_ticks, query=None, native_timing=None, observations=()):
    """Compare previewed transfer plans to the currently available physics steps."""
    if name not in _GRASP_TOOLS or type(remaining_ticks) is not int or remaining_ticks < 0:
        return None
    options = []
    native_timing = native_timing or {}
    policy_remaining = remaining_ticks
    remaining_ticks = min(remaining_ticks, native_timing.get('remaining_native_collection_ticks', remaining_ticks))
    extra = native_timing.get('additional_stage_lower_bound_ticks', {})
    workflow_floor = native_timing.get('whole_workflow_lower_bound_ticks')
    for identity, stages in _transfer_rows(name, result, query or {}):
        arm_ticks = sum(stages.values())
        known = arm_ticks + sum(extra.values())
        if workflow_floor is not None and workflow_floor > remaining_ticks:
            status = 'completed_workflow_exceeds_remaining_ticks_at_native_minimum'
        elif known > remaining_ticks:
            status = 'checked_plan_exceeds_remaining_ticks'
        else:
            status = 'known_cost_fits_completion_unverified'
        missing = [stage for stage in _ARM_STAGES if stage not in stages]
        options.append({**identity, 'checked_arm_stage_ticks': stages, 'checked_arm_ticks': arm_ticks,
                        'known_plan_ticks': known, 'remaining_after_known_ticks': remaining_ticks - known,
                        'budget_status': status, **({'unpriced_arm_stages': missing} if missing else {})})
    pickups = {}
    close = extra.get('close')
    for identity, stages in _transfer_rows(name, result, query or {}, pickup_only=True):
        arm_ticks = sum(stages.values())
        known = arm_ticks + (close if close is not None else 0)
        pickups.setdefault(identity['candidate_id'], {
            **identity, 'checked_pickup_stage_ticks': stages, 'checked_pickup_arm_ticks': arm_ticks,
            **({'native_close_minimum_ticks': close} if close is not None else {}),
            'known_pickup_ticks': known, 'remaining_after_known_pickup_ticks': remaining_ticks - known})
    pickup_options = sorted(pickups.values(), key=lambda row: row['known_pickup_ticks'])[:4]
    if not options and not pickup_options:
        return None
    options.sort(key=lambda row: ('unpriced_arm_stages' in row, row['known_plan_ticks']))
    relevant = {(row.get('arm'), row.get('label')) for row in options + pickup_options}
    past, past_pickups = {}, {}
    for row in observations:
        arm, label = row['arm'], row['label']
        if (arm, label) not in relevant:
            continue
        lift_outcome = row.get('lift_outcome')
        if lift_outcome:
            past_pickups[arm, label, lift_outcome] = row
        if lift_outcome != 'object_slip':
            past[arm, label, row['operation']] = {
                key: row[key] for key in ('arm', 'label', 'operation', 'after_native_tick', 'measured_stage_ticks')}
    recent_pickups = sorted(past_pickups.values(), key=lambda row: row['after_native_tick'])[-4:]
    unknown = ['support_probes', 'pose_convergence', 'attachment_changes_and_replanning']
    unknown.extend(('close_above_native_minimum', 'release_above_native_minimum', 'retreat_above_native_minimum')
                   if extra else ('close', 'release', 'retreat'))
    return {'remaining_ticks': remaining_ticks, **({'rollout_remaining_ticks': policy_remaining}
                                                   if policy_remaining != remaining_ticks else {}),
            'options': options, 'unpriced_workflow_costs': unknown,
            **({'pickup_only_options': pickup_options, 'unpriced_pickup_workflow_costs': [
                    'delivery', 'release', 'retreat', 'trial_lift_corrections', 'pose_convergence',
                    'close_above_native_minimum' if close is not None else 'close']} if pickup_options else {}),
            **({'native_requirements': native_timing} if native_timing else {}),
            **({'prior_observed_stage_costs': list(past.values())} if past else {}),
            **({'prior_observed_pickup_attempts': recent_pickups} if recent_pickups else {}),
            'scope': ('Only the checked plan and any configured minimum extra stages are priced. Replanning, support '
                      'probes, extra settling and physical verification remain unpriced. Prior costs are observations.')}

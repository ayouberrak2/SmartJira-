"""Schema and feasibility validation for SFT project delivery records."""

from collections import defaultdict
from typing import Any

REQUIRED_TOP_KEYS = ("instruction", "input", "output", "split", "source")
REQUIRED_INPUT_KEYS = (
    "project_id",
    "project_name",
    "requirements",
    "stack",
    "team",
    "sprint_length_workdays",
    "deadline_workdays",
)
REQUIRED_OUTPUT_KEYS = ("epics", "tasks", "sprints")
VALID_COMPLEXITIES = {"simple", "medium", "complex"}


def validate_sft_record(
    rec: dict[str, Any],
    require_valid_dag: bool = True,
    require_capacity_feasible: bool = True,
    require_requirement_coverage: bool = True,
) -> list[str]:
    """Validate structure, requirement coverage, DAG order, and capacity constraints."""
    errors: list[str] = []

    for key in REQUIRED_TOP_KEYS:
        if key not in rec:
            errors.append(f"Missing top-level key: {key}")
    if errors:
        return errors

    inp = rec["input"]
    out = rec["output"]
    if not isinstance(inp, dict) or not isinstance(out, dict):
        return ["input and output must be dicts"]

    for key in REQUIRED_INPUT_KEYS:
        if key not in inp:
            errors.append(f"Missing input key: {key}")
    for key in REQUIRED_OUTPUT_KEYS:
        if key not in out:
            errors.append(f"Missing output key: {key}")
    if errors:
        return errors

    team = inp["team"]
    tasks = out["tasks"]
    epics = out["epics"]
    sprints = out["sprints"]
    if not team or not tasks or not epics or not sprints:
        return ["team, tasks, epics, and sprints must be non-empty"]

    team_map = {m["id"]: m for m in team if isinstance(m, dict) and "id" in m}
    req_ids = {r["id"] for r in inp["requirements"] if isinstance(r, dict) and "id" in r}

    if require_requirement_coverage:
        covered_reqs = {
            us["requirement_id"]
            for ep in epics
            for us in ep.get("user_stories", [])
            if "requirement_id" in us
        }
        if covered_reqs != req_ids:
            errors.append(f"Requirement coverage mismatch: covered={sorted(covered_reqs)} expected={sorted(req_ids)}")

    task_map: dict[str, dict[str, Any]] = {}
    intervals: dict[tuple[str, int], list[tuple[int, int]]] = defaultdict(list)
    sprint_hours: dict[tuple[str, int], int] = defaultdict(int)

    for t in tasks:
        tid = t.get("id")
        if not tid or tid in task_map:
            errors.append(f"Invalid or duplicate task id: {tid}")
            continue
        task_map[tid] = t

        if t.get("complexity") not in VALID_COMPLEXITIES:
            errors.append(f"Invalid complexity on {tid}: {t.get('complexity')}")

        member_id = t.get("assigned_member")
        member = team_map.get(member_id)
        if not member:
            errors.append(f"Unknown assigned_member '{member_id}' on {tid}")
            continue

        if require_capacity_feasible:
            if member.get("role") != t.get("role"):
                errors.append(f"Role mismatch on {tid}: task={t.get('role')} vs member={member.get('role')}")
            start_h = t.get("start_work_hour", 0)
            end_h = t.get("end_work_hour", 0)
            est_h = t.get("estimated_hours", 0)
            if end_h - start_h != est_h or est_h <= 0:
                errors.append(f"Invalid hours on {tid}: {start_h}..{end_h} vs est={est_h}")
            key = (member_id, t.get("sprint", 1))
            sprint_hours[key] += est_h
            if sprint_hours[key] > member.get("available_hours_per_sprint", 0):
                errors.append(f"Sprint capacity exceeded for {member_id} on {tid}")
            intervals[key].append((start_h, end_h))

    if require_capacity_feasible:
        for key, ivs in intervals.items():
            ivs.sort()
            for i in range(len(ivs) - 1):
                if ivs[i][1] > ivs[i + 1][0]:
                    errors.append(f"Overlapping task schedule for {key}: {ivs}")
                    break

    if require_valid_dag:
        for t in tasks:
            tid = t["id"]
            for dep in t.get("dependencies", []):
                dt = task_map.get(dep)
                if not dt:
                    errors.append(f"Missing dependency '{dep}' on {tid}")
                elif (dt["sprint"], dt["end_work_hour"]) > (t["sprint"], t["start_work_hour"]):
                    errors.append(f"Dependency timing violation: {dep} -> {tid}")

    return errors

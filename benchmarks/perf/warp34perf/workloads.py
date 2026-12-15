"""Engine-independent payloads; synthetic sizes are bytes, never claimed as tokens."""

import copy
import json
import re


_SHELL_TOOL_RE = re.compile(r"(bash|shell|exec|terminal|cmd|run_command|command)", re.I)
_EDIT_TOOL_RE = re.compile(r"(edit|write|replace|patch|create|insert|multi_edit)", re.I)
_HEAVY_CMD_RE = re.compile(
    r"\b(pytest|unittest|cargo|npm|pnpm|yarn|tox|mypy|ruff|flake8|make|cmake|ninja|gcc|clang|python\s+-m\s+pytest)\b",
    re.I,
)


def coalesce_turns(turns, live_turns):
    """Chronologically coalesce a long trajectory into `live_turns` live LLM turns.

    Preserves 100% of the real tool calls and observations in exact chronological
    order so final prompt context matches the full intact trace while bounding the
    number of live generation steps.
    """
    if live_turns is None or live_turns >= len(turns):
        return turns
    if live_turns < 1:
        raise ValueError("live_turns must be >= 1")
    if live_turns == 1:
        merged_users = [t["user"] for t in turns if t.get("user")]
        merged_tools = [tool for t in turns for tool in t.get("tools", [])]
        return [{"user": "\n\n".join(merged_users) if merged_users else None, "tools": merged_tools}]

    # Keep turn 0's initial user prompt intact as the first turn, then partition
    # remaining turns into (live_turns - 1) chronologically ordered groups balanced
    # by total character weight so context grows smoothly toward 128K+.
    def _turn_weight(turn):
        w = len(turn.get("user") or "")
        for tool in turn.get("tools", []):
            w += len(tool.get("name") or "") + len(tool.get("result") or "")
            w += len(json.dumps(tool.get("arguments") or {}, sort_keys=True))
        return max(1, w)

    rest = turns[1:]
    groups = [turns[:1]]
    target_groups = live_turns - 1
    weights = [_turn_weight(t) for t in rest]
    total_w = sum(weights)
    cursor = 0
    for g_idx in range(target_groups):
        remaining_groups = target_groups - g_idx
        remaining_turns = len(rest) - cursor
        if remaining_groups == 1:
            groups.append(rest[cursor:])
            break
        remaining_w = sum(weights[cursor:])
        goal_w = remaining_w / remaining_groups
        acc = 0
        start = cursor
        while cursor < len(rest) - (remaining_groups - 1):
            acc += weights[cursor]
            cursor += 1
            if acc >= goal_w:
                break
        if cursor == start:
            cursor += 1
        groups.append(rest[start:cursor])

    coalesced = []
    for g_idx, group in enumerate(groups):
        users = [t["user"] for t in group if t.get("user")]
        tools = [tool for t in group for tool in t.get("tools", [])]
        user_val = "\n\n".join(users) if users else None
        if g_idx == 0 and not user_val:
            user_val = turns[0].get("user")
        coalesced.append({"user": user_val, "tools": tools})
    return coalesced


def estimate_tool_wait_s(turn, rng, *, scale=1.0, min_s=0.15, max_s=10.0):
    """Estimate a realistic, seeded tool-execution pause (seconds) for a replayed turn.

    Models coding-agent client-side tool latency (fast file reads/searches, medium
    file edits, slower shell/pytest/build runs) so concurrent workers organically
    desynchronize instead of hammering the server continuously.
    """
    if scale <= 0:
        return 0.0
    tools = (turn or {}).get("tools") or []
    if not tools:
        return round(rng.uniform(0.2, 0.5) * scale, 4)

    total = 0.0
    for tool in tools:
        name = tool.get("name") or ""
        args_str = json.dumps(tool.get("arguments") or {}, sort_keys=True)
        result_len = len(tool.get("result") or "")
        if _SHELL_TOOL_RE.search(name):
            if _HEAVY_CMD_RE.search(args_str):
                base = rng.uniform(2.5, 6.0)
            else:
                base = rng.uniform(0.7, 2.2)
        elif _EDIT_TOOL_RE.search(name):
            base = rng.uniform(0.35, 1.0)
        else:
            base = rng.uniform(0.15, 0.55)
        # Mild I/O cost for large tool outputs, capped per tool.
        io_extra = min(1.0, (result_len / 32768.0) * 0.25)
        # Parallel/coalesced tool batches overlap partially; sublinear accumulation.
        total = max(total, base + io_extra) + 0.15 * min(base, 1.0)

    clamped = max(min_s, min(max_s, total))
    return round(clamped * scale, 4)


def agent_trajectory(data, index):
    if not isinstance(data, dict):
        raise ValueError("agent fixture must be a JSON object")
    if "trajectories" in data:
        if "turns" in data:
            raise ValueError("agent fixture cannot specify both turns and trajectories")
        trajectories = data["trajectories"]
        if not isinstance(trajectories, list) or not trajectories:
            raise ValueError("agent replay requires nonempty trajectories")
        traj = trajectories[index % len(trajectories)]
    else:
        traj = data
    if (not isinstance(traj, dict) or not isinstance(traj.get("system"), str)
            or not traj.get("turns") or not isinstance(traj["turns"], list)):
        raise ValueError("agent replay requires system and turns")
    return traj


def messages(case, index, namespace):
    data = case["fixture_data"]
    cache = case.get("cache", "unique")
    # Put the nonce FIRST, before the shared system text, to defeat prefix reuse.
    tag = f"Benchmark session: {namespace}:{index if cache == 'unique' else 'shared'}.\n"
    if case.get("kind", "text") == "agent_replay":
        traj = agent_trajectory(data, index)
        return [{"role": "system", "content": tag + traj["system"]}]
    prompt = data["prompts"][index % len(data["prompts"])]
    repeats = case.get("context_repetitions", 1)
    if not isinstance(repeats, int) or isinstance(repeats, bool) or repeats < 1:
        raise ValueError("context_repetitions must be a positive integer")
    context = data.get("context", "") * repeats
    return [{"role": "system", "content": tag + data.get("system", "You are a helpful assistant.")},
            {"role": "user", "content": context + prompt}]


def body(engine, case, history):
    payload = {"model": engine["model"], "messages": copy.deepcopy(history),
               "max_tokens": case["max_tokens"], "temperature": 0,
               "stream": True, "stream_options": {"include_usage": True}}
    payload.update(copy.deepcopy(engine.get("request_overrides", {})))
    if case.get("kind", "text") == "agent_replay":
        payload["tool_choice"] = "none"
    return payload


def append_replay(history, turn, session, step):
    """Replay recorded observations, not an autonomous tool execution score.

    Tools never execute commands or read the local filesystem. Actual generated
    assistant prose is kept in history by the runner before this is called.
    Follow-up turns in Open-SWE-Traces-style tool loops may omit `user` (`None`)
    so the single initial user query remains `last_query` and prior `<think>`
    blocks stay prefix-cached verbatim across engines.
    """
    if turn.get("user") is not None:
        history.append({"role": "user", "content": turn["user"]})
    tools = turn.get("tools", [])
    if tools:
        calls = [{"id": f"replay_{session}_{step}_{i}", "type": "function",
                  "function": {"name": tool["name"],
                               "arguments": json.dumps(tool["arguments"], sort_keys=True)}}
                 for i, tool in enumerate(tools)]
        history.append({"role": "assistant", "content": None, "tool_calls": calls})
        history.extend({"role": "tool", "tool_call_id": call["id"], "content": tool["result"]}
                       for call, tool in zip(calls, tools))


def decision_request(case, index, namespace):
    data = case["fixture_data"]
    requests = data.get("requests")
    if not isinstance(requests, list) or not requests:
        raise ValueError("decision fixture requires nonempty requests")
    item = copy.deepcopy(requests[index % len(requests)])
    cache = case.get("cache", "unique")
    tag = f"Benchmark session: {namespace}:{index if cache == 'unique' else 'shared'}.\n"
    repeats = case.get("context_repetitions", 1)
    if not isinstance(repeats, int) or isinstance(repeats, bool) or not 1 <= repeats <= 256:
        raise ValueError("context_repetitions must be an integer in 1..256")
    state = item["state"]
    if isinstance(state, str):
        item["state"] = tag + (state * repeats)
    elif isinstance(state, dict):
        merged = {"_benchmark_session": tag.strip(), **state}
        if repeats > 1:
            merged["_context_padding"] = [copy.deepcopy(state) for _ in range(repeats - 1)]
        item["state"] = merged
    elif isinstance(state, list):
        item["state"] = [tag.strip(), *(state * repeats)]
    return item


def decision_body(engine, case, item):
    payload = {
        "model": engine["model"],
        "state": copy.deepcopy(item["state"]),
        "questions": copy.deepcopy(item["questions"]),
    }
    if "order_passes" in case:
        payload["order_passes"] = case["order_passes"]
    payload.update(copy.deepcopy(engine.get("request_overrides", {})))
    return payload


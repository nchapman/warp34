"""Validated, engine-agnostic experiment descriptions. Paths are config-relative."""

import copy
import gzip
import hashlib
import json
import math
import re
from pathlib import Path
import tomllib
from urllib.parse import urlsplit


def load_fixture(path):
    path = Path(path)
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            return json.load(fh)
    return json.loads(path.read_text(encoding="utf-8"))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def _validate_agent_trajectory(traj):
    if (not isinstance(traj, dict) or not isinstance(traj.get("system"), str)
            or not traj.get("turns") or not isinstance(traj["turns"], list)):
        raise ValueError("agent fixture requires system and turns")
    if "id" in traj and (not isinstance(traj["id"], str) or not traj["id"].strip()):
        raise ValueError("trajectory id must be a nonempty string")
    for turn_idx, turn in enumerate(traj["turns"]):
        if not isinstance(turn, dict):
            raise ValueError("agent turn must be an object")
        user_text = turn.get("user")
        tools = turn.get("tools", [])
        if not isinstance(tools, list):
            raise ValueError("agent turn tools must be a list")
        if turn_idx == 0:
            if not isinstance(user_text, str) or not user_text:
                raise ValueError("first agent turn needs nonempty user text")
        elif user_text is not None and not isinstance(user_text, str):
            raise ValueError("agent turn user must be a string or null")
        elif user_text is None and not tools:
            raise ValueError("tool-only follow-up agent turn needs at least one tool")
        for tool in tools:
            if not isinstance(tool, dict) or not all(isinstance(tool.get(k), str) for k in ("name", "result")):
                raise ValueError("replayed tool needs name, result, and arguments")
            if not isinstance(tool.get("arguments"), dict):
                raise ValueError("replayed tool arguments must be an object")


def _validate_decision_request(req):
    if not isinstance(req, dict):
        raise ValueError("decision request entry must be an object")
    if "id" in req and (not isinstance(req["id"], str) or not req["id"].strip()):
        raise ValueError("decision request id must be a nonempty string")
    if not isinstance(req.get("state"), (str, dict, list)) or (
        isinstance(req["state"], str) and not req["state"].strip()
    ):
        raise ValueError("decision request requires nonempty state")
    questions = req.get("questions")
    if not isinstance(questions, dict) or not questions:
        raise ValueError("decision request requires nonempty questions object")
    for qk, q in questions.items():
        if not isinstance(qk, str) or not qk.strip() or not isinstance(q, dict):
            raise ValueError("decision question must be a named object")
        if q.get("type") not in ("noul", "choice", "score"):
            raise ValueError("decision question type must be noul, choice, or score")
        if not isinstance(q.get("instructions"), (str, dict, list)):
            raise ValueError("decision question requires instructions")
    if "expected" in req and not isinstance(req["expected"], dict):
        raise ValueError("decision request expected must be an object")


def positive(value, name, *, zero=False, integer=False):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value < 0 or (not zero and value == 0)
            or (integer and not isinstance(value, int))):
        raise ValueError(f"{name} must be a {'nonnegative' if zero else 'positive'} "
                         f"{'integer' if integer else 'number'}")


def load(path):
    path = Path(path).resolve()
    with path.open("rb") as f:
        cfg = tomllib.load(f)
    if cfg.get("schema_version") != 1:
        raise ValueError("schema_version must be 1")
    defaults = cfg.get("engine_defaults", {})
    raw_engines, cases = cfg.get("engines", []), cfg.get("cases", [])
    if not isinstance(defaults, dict):
        raise ValueError("engine_defaults must be a table")
    for collection, name in ((raw_engines, "engines"), (cases, "cases")):
        if not isinstance(collection, list) or any(not isinstance(item, dict) for item in collection):
            raise ValueError(f"{name} must be an array of tables")
    engines = [{**defaults, **engine} for engine in raw_engines]
    cfg["engines"] = engines
    if not engines or not cases:
        raise ValueError("engines and cases must not be empty")
    for collection, label in ((engines, "engine"), (cases, "case")):
        ids = [item.get("id") for item in collection]
        if any(not isinstance(i, str) or not i or not all(c.isalnum() or c in "_-" for c in i)
               for i in ids) or len(set(ids)) != len(ids):
            raise ValueError(f"{label} ids must be unique nonempty alphanumeric/_/- strings")
    for engine in engines:
        if not isinstance(engine.get("engine"), str) or not engine["engine"].strip():
            raise ValueError(f"{engine['id']}: engine name required")
        if isinstance(engine.get("gpu_count"), bool) or engine.get("gpu_count") not in (1, 2):
            raise ValueError(f"{engine['id']}: gpu_count must be 1 or 2")
        engine.setdefault("enabled", True)
        engine.setdefault("support", "unverified")
        if not isinstance(engine["enabled"], bool):
            raise ValueError("enabled must be a boolean")
        if engine["support"] not in ("supported", "unverified", "unsupported"):
            raise ValueError("support must be supported, unverified, or unsupported")
        if not engine["enabled"] or engine["support"] == "unsupported":
            if not isinstance(engine.get("skip_reason"), str) or not engine["skip_reason"].strip():
                raise ValueError("disabled/unsupported deployments require a nonempty skip_reason")
        if "base_url" in engine:
            if not isinstance(engine["base_url"], str):
                raise ValueError("base_url must be a string")
            url = urlsplit(engine["base_url"])
            if (url.scheme not in ("http", "https") or not url.hostname or url.username
                    or url.password or url.query or url.fragment):
                raise ValueError(f"{engine['id']}: base_url needs http(s), no credentials/query/fragment")
            if url.port is not None and url.port == 0:
                raise ValueError("base_url port must be in 1..65535")
        if "api_key_env" in engine and (not isinstance(engine["api_key_env"], str)
                or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", engine["api_key_env"])):
            raise ValueError("api_key_env must be an environment variable name")
        if not engine["enabled"] or engine["support"] == "unsupported":
            continue
        if "base_url" not in engine:
            raise ValueError("runnable deployments require a base_url string")
        if not isinstance(engine.get("model"), str) or not engine["model"]:
            raise ValueError(f"{engine['id']}: model required")
        for key in ("engine", "version", "model_revision", "weight_format", "kv_format",
                    "parallelism", "speculation", "cache_config", "launch_command"):
            if not isinstance(engine.get(key), str) or not engine[key]:
                raise ValueError(f"{engine['id']}: {key} must be recorded (use 'unknown' if needed)")
        if not isinstance(engine.get("request_overrides", {}), dict):
            raise ValueError("request_overrides must be a table")
        reserved = {"model", "messages", "stream", "stream_options", "max_tokens", "n",
                    "state", "questions", "decisions"}
        if reserved.intersection(engine.get("request_overrides", {})):
            raise ValueError("request_overrides cannot replace workload/stream/model fields")
    run = cfg.setdefault("run", {})
    if not isinstance(run, dict):
        raise ValueError("run must be a table")
    for key, default, zero, integer in (("repetitions", 3, False, True),
                                      ("warmup_requests", 2, True, True),
                                      ("timeout_s", 180, False, False),
                                      ("max_inflight", 128, False, True),
                                      ("seed", 34, True, True)):
        run.setdefault(key, default)
        positive(run[key], key, zero=zero, integer=integer)
    for case in cases:
        if case.get("kind", "text") not in ("text", "agent_replay", "decision"):
            raise ValueError("kind must be text, agent_replay, or decision")
        if "order_passes" in case:
            if (case.get("kind", "text") != "decision"
                    or isinstance(case["order_passes"], bool)
                    or case["order_passes"] not in (1, 2)):
                raise ValueError("order_passes must be 1 or 2 on a decision case")
        for key, default in (("requests", 32), ("concurrency", 1), ("max_tokens", 128)):
            case.setdefault(key, default)
            positive(case[key], key, integer=True)
        if case.get("arrival", "closed") not in ("closed", "poisson", "fixed"):
            raise ValueError("arrival must be closed, poisson, or fixed")
        if case.get("arrival", "closed") != "closed":
            positive(case.get("rate_rps"), "rate_rps")
        if case.get("cache", "unique") not in ("unique", "primed", "natural"):
            raise ValueError("cache must be unique, primed, or natural")
        positive(case.get("think_time_s", 0), "think_time_s", zero=True)
        if case.get("tool_wait_mode", "fixed") not in ("fixed", "realistic"):
            raise ValueError("tool_wait_mode must be fixed or realistic")
        positive(case.get("tool_wait_scale", 1.0), "tool_wait_scale", zero=True)
        positive(case.get("stagger_s", 0.0), "stagger_s", zero=True)
        if "live_turns" in case:
            if case.get("kind", "text") != "agent_replay":
                raise ValueError("live_turns is only valid on agent_replay cases")
            positive(case["live_turns"], "live_turns", integer=True)
        positive(case.get("context_repetitions", 1), "context_repetitions", integer=True)
        if "mix" in case:
            if case.get("kind", "text") != "text" or not isinstance(case["mix"], list) or not case["mix"]:
                raise ValueError("mix requires a nonempty list of text request shapes")
            for shape in case["mix"]:
                if not isinstance(shape, dict):
                    raise ValueError("mix shapes must be tables")
                if set(shape) - {"context_repetitions", "max_tokens"}:
                    raise ValueError("mix shapes accept context_repetitions and max_tokens only")
                for key, value in shape.items():
                    positive(value, key, integer=True)
        for key in ("ttft_slo_ms", "e2e_slo_ms", "tpot_slo_ms"):
            if key in case:
                positive(case[key], key)
        if "fixture" not in case:
            raise ValueError(f"{case['id']}: fixture required")
        fixture = path.parent / case["fixture"]
        data = load_fixture(fixture)
        if not isinstance(data, dict):
            raise ValueError("fixture must be a JSON object")
        if case.get("kind", "text") == "agent_replay":
            if "trajectories" in data:
                if "turns" in data:
                    raise ValueError("agent fixture cannot specify both turns and trajectories")
                trajectories = data["trajectories"]
                if not isinstance(trajectories, list) or not trajectories:
                    raise ValueError("agent fixture trajectories must be a nonempty list")
                seen_ids = set()
                for traj in trajectories:
                    _validate_agent_trajectory(traj)
                    tid = traj.get("id")
                    if tid is not None:
                        if tid in seen_ids:
                            raise ValueError(f"duplicate trajectory id {tid!r}")
                        seen_ids.add(tid)
            else:
                _validate_agent_trajectory(data)
        elif case.get("kind", "text") == "decision":
            requests = data.get("requests")
            if not isinstance(requests, list) or not requests:
                raise ValueError("decision fixture requires nonempty requests")
            seen_ids = set()
            for req in requests:
                _validate_decision_request(req)
                rid = req.get("id")
                if rid is not None:
                    if rid in seen_ids:
                        raise ValueError(f"duplicate decision request id {rid!r}")
                    seen_ids.add(rid)
        elif (not isinstance(data.get("prompts"), list) or not data["prompts"]
              or any(not isinstance(p, str) or not p for p in data["prompts"])):
            raise ValueError("text fixture requires nonempty prompts")
        case["fixture_data"] = data
        case["fixture_sha256"] = digest(data)
    presets = cfg.get("presets", {})
    if not isinstance(presets, dict):
        raise ValueError("presets must be a table")
    from .presets import apply_preset
    for name in presets:
        if name not in ("quick", "full", "release"):
            raise ValueError(f"unknown preset {name!r}")
        apply_preset(cfg, name)
    return cfg


def public_config(cfg):
    """Config contains environment variable *names*, never resolved credentials."""
    return copy.deepcopy(cfg)

# SPDX-FileCopyrightText: 2026 Hyperloom contributors
# SPDX-License-Identifier: MIT

"""Sealed numerical cases and matched, independently confirmed performance evidence.

The external harness is trusted to execute the declared reset/oracle protocols.
Statistics describe these observations, not a global optimum or selection-adjusted
confidence. No failed or incomplete pair is discarded by this implementation.
"""

from __future__ import annotations

import math
import random
from typing import Any

from hyperloom.common.env_safety import is_allowed_external_env_key, valid_env_key

from .contract import EngineContractError, number


def validate_policy(policy: Any, objective: dict[str, str]) -> None:
    """Validate the public v2 evidence policy before executing a command."""
    keys = {
        "cases",
        "checks",
        "metrics",
        "minimum_pairs",
        "minimum_gain_pct",
        "device",
        "capabilities",
        "environment_keys",
    }
    if not isinstance(policy, dict) or set(policy) != keys:
        raise EngineContractError(f"qualification requires exactly {sorted(keys)}")
    if type(policy["minimum_pairs"]) is not int or policy["minimum_pairs"] < 3:
        raise EngineContractError("qualification.minimum_pairs must be an integer >= 3")
    if number(policy["minimum_gain_pct"], "minimum_gain_pct") < 0:
        raise EngineContractError("minimum_gain_pct must be nonnegative")
    for name in ("cases", "checks", "metrics", "device", "capabilities"):
        if not isinstance(policy[name], dict) or not policy[name]:
            raise EngineContractError(f"qualification.{name} must be a nonempty object")
    if not isinstance(policy["device"].get("architecture"), str) or not policy["device"]["architecture"]:
        raise EngineContractError("qualification.device.architecture is required")
    names = policy["environment_keys"]
    if not isinstance(names, list) or any(
        not isinstance(name, str)
        or not valid_env_key(name)
        or not is_allowed_external_env_key(name)
        or name.upper().startswith(("ENGINE_", "HYPERLOOM_"))
        for name in names
    ):
        raise EngineContractError("environment_keys must list non-secret tuning variables")
    if len(set(names)) != len(names):
        raise EngineContractError("environment_keys must be unique")
    for name, bounds in policy["capabilities"].items():
        if (
            not name
            or not isinstance(bounds, dict)
            or not isinstance(bounds.get("unit"), str)
            or not bounds["unit"]
            or set(bounds) - {"unit", "min", "max"}
        ):
            raise EngineContractError(f"invalid machine capability {name!r}")
        for side in ("min", "max"):
            if side in bounds:
                number(bounds[side], f"{name}.{side}")
        if bounds.get("min", -math.inf) > bounds.get("max", math.inf):
            raise EngineContractError(f"inverted machine capability {name!r}")
    for name, case in policy["cases"].items():
        if (
            not name
            or not isinstance(case, dict)
            or any(not isinstance(case.get(k), str) or not case[k] for k in ("reset_protocol", "oracle_protocol"))
        ):
            raise EngineContractError(f"case {name!r} needs explicit reset_protocol and oracle_protocol")
    for name, bounds in policy["checks"].items():
        if not name or not isinstance(bounds, dict) or not bounds or set(bounds) - {"min", "max"}:
            raise EngineContractError(f"invalid numerical check {name!r}")
        for side, value in bounds.items():
            number(value, f"{name}.{side}")
        if bounds.get("min", -math.inf) > bounds.get("max", math.inf):
            raise EngineContractError(f"inverted numerical check {name!r}")
    for name, metric in policy["metrics"].items():
        if not name or not isinstance(metric, dict) or set(metric) != {"unit", "direction", "max_regression_pct"}:
            raise EngineContractError(f"invalid metric policy {name!r}")
        if (
            not isinstance(metric["unit"], str)
            or not metric["unit"]
            or metric["direction"] not in ("maximize", "minimize")
        ):
            raise EngineContractError(f"invalid metric unit/direction {name!r}")
        if not 0 <= number(metric["max_regression_pct"], name) < 100:
            raise EngineContractError("max_regression_pct must be in [0, 100)")
    primary = policy["metrics"].get(objective["metric"], {})
    if primary.get("unit") != objective["unit"] or primary.get("direction") != "maximize":
        raise EngineContractError("qualification must include the maximized objective with its fixed unit")


def validate_numerics(policy: dict[str, Any], validation: dict[str, Any]) -> None:
    """Require every sealed case/check and preserve the observed numerical errors."""
    cases = validation.get("cases")
    if not isinstance(cases, dict) or set(cases) != set(policy["cases"]):
        raise EngineContractError("validation must cover exactly the sealed cases")
    for name, row in cases.items():
        if not isinstance(row, dict) or row.get("workload") != policy["cases"][name] or row.get("passed") is not True:
            raise EngineContractError(f"numerical case {name} did not pass the sealed workload")
        checks = row.get("checks")
        if not isinstance(checks, dict) or set(checks) != set(policy["checks"]):
            raise EngineContractError(f"numerical case {name} omitted or added checks")
        for check, bounds in policy["checks"].items():
            value = number(checks[check], f"{name}.{check}")
            if value < bounds.get("min", -math.inf) or value > bounds.get("max", math.inf):
                raise EngineContractError(f"numerical check failed: {name}.{check}={value}")


def _observation(row: Any, policy: dict[str, Any], objective: str) -> tuple[float, float]:
    if not isinstance(row, dict) or set(row) != {"work_units", "elapsed_s", "metrics"}:
        raise EngineContractError("observation requires work_units, elapsed_s, metrics")
    work = number(row["work_units"], "work_units", positive=True)
    elapsed = number(row["elapsed_s"], "elapsed_s", positive=True)
    metrics = row["metrics"]
    if not isinstance(metrics, dict) or set(metrics) != set(policy["metrics"]):
        raise EngineContractError("observation must report exactly the sealed metrics")
    for name, value in metrics.items():
        number(value, name, positive=True)
    if not math.isclose(metrics[objective], work / elapsed, rel_tol=1e-9):
        raise EngineContractError("objective must equal work_units / elapsed_s")
    return work, elapsed


def _interval(pairs: list[dict[str, Any]], metric: str, direction: str, *, objective: bool = False) -> list[float]:
    """Deterministic paired percentile bootstrap, retaining pair correlation."""
    values = []
    rng = random.Random(0)
    for _ in range(2000):
        draw = rng.choices(pairs, k=len(pairs))
        baseline = number(sum(p["baseline"]["metrics"][metric] for p in draw), "baseline sum", positive=True)
        candidate = number(sum(p["candidate"]["metrics"][metric] for p in draw), "candidate sum", positive=True)
        if objective:
            gain = 100 * (baseline / candidate - 1)
        else:
            gain = 100 * (candidate / baseline - 1) * (1 if direction == "maximize" else -1)
        values.append(number(gain, "bootstrap gain"))
    values.sort()
    return [values[49], values[1950]]


def assess(
    policy: dict[str, Any], measurement: dict[str, Any], *, objective: str, baseline_id: str, phase: str
) -> dict[str, Any]:
    """Derive the aggregate and gate from complete alternating pairs per case."""
    if measurement.get("phase") != phase or measurement.get("baseline_candidate_id") != baseline_id:
        raise EngineContractError("measurement phase or baseline identity changed")
    cases = measurement.get("cases")
    if not isinstance(cases, dict) or set(cases) != set(policy["cases"]):
        raise EngineContractError("measurement must cover exactly the sealed workload cases")
    summary, pair_ids, reasons = {}, set(), []
    work_sum, elapsed_sum, baseline_elapsed = 0.0, 0.0, 0.0
    for name, row in cases.items():
        if not isinstance(row, dict) or row.get("workload") != policy["cases"][name]:
            raise EngineContractError(f"measurement case {name} changed the sealed workload")
        pairs = row.get("pairs")
        if not isinstance(pairs, list) or len(pairs) < policy["minimum_pairs"]:
            raise EngineContractError(f"case {name} has too few matched pairs")
        durations = {"baseline": 0.0, "candidate": 0.0}
        for index, pair in enumerate(pairs):
            if not isinstance(pair, dict) or set(pair) != {"pair_id", "order", "baseline", "candidate"}:
                raise EngineContractError("incomplete matched pair")
            pair_id = pair["pair_id"]
            if not isinstance(pair_id, str) or not pair_id or pair_id in pair_ids:
                raise EngineContractError("pair identities must be unique")
            pair_ids.add(pair_id)
            order = ["baseline", "candidate"] if index % 2 == 0 else ["candidate", "baseline"]
            if pair["order"] != order:
                raise EngineContractError("matched pairs must alternate execution order")
            before = _observation(pair["baseline"], policy, objective)
            after = _observation(pair["candidate"], policy, objective)
            if before[0] != after[0]:
                raise EngineContractError("matched observations must perform equal work")
            work_sum += after[0]
            elapsed_sum += after[1]
            baseline_elapsed += before[1]
            durations["baseline"] += before[1]
            durations["candidate"] += after[1]
        intervals = {}
        for metric, rule in policy["metrics"].items():
            # The primary speedup uses ratio of total durations, matching the
            # aggregate objective, rather than averaging reported throughputs.
            if metric == objective:
                synthetic = [
                    {
                        "baseline": {"metrics": {metric: p["baseline"]["elapsed_s"]}},
                        "candidate": {"metrics": {metric: p["candidate"]["elapsed_s"]}},
                    }
                    for p in pairs
                ]
                interval = _interval(synthetic, metric, "minimize", objective=True)
            else:
                interval = _interval(pairs, metric, rule["direction"])
            intervals[metric] = interval
            threshold = policy["minimum_gain_pct"] if metric == objective else -rule["max_regression_pct"]
            if interval[0] < threshold:
                reasons.append(f"{name}.{metric}: lower 95% bound {interval[0]:.3f}% < {threshold}%")
        summary[name] = {
            "pairs": len(pairs),
            "gain_pct": number(100 * (durations["baseline"] / durations["candidate"] - 1), "case gain"),
            "intervals_pct": intervals,
        }
    for value in (work_sum, elapsed_sum, baseline_elapsed):
        number(value, "aggregate", positive=True)
    objective_value = number(work_sum / elapsed_sum, "aggregate objective", positive=True)
    if not math.isclose(number(measurement.get(objective), objective), objective_value, rel_tol=1e-9):
        raise EngineContractError("reported aggregate differs from sum(work_units) / sum(elapsed_s)")
    return {
        "phase": phase,
        "baseline_candidate_id": baseline_id,
        "objective": objective_value,
        "baseline_objective": number(work_sum / baseline_elapsed, "baseline objective", positive=True),
        "gain_pct": number(100 * (baseline_elapsed / elapsed_sum - 1), "aggregate gain"),
        "eligible_for_keep": not reasons,
        "reasons": reasons,
        "cases": summary,
        "pair_ids": sorted(pair_ids),
        "confidence_method": "paired percentile bootstrap, 2000 draws, 95%; conditional on supplied observations",
        "aggregation": "ratio of sums; equal work within each pair; every case must meet its own bounds",
    }


def confirmed(exploration: dict[str, Any], confirmation: dict[str, Any], *, baseline_exists: bool) -> dict[str, Any]:
    """Fresh confirmation is mandatory; a self-comparison only establishes baseline."""
    if set(exploration["pair_ids"]) & set(confirmation["pair_ids"]):
        raise EngineContractError("confirmation reused exploratory observation identities")
    return {
        "level": "v2_matched_confirmation",
        "exploration": exploration,
        "confirmation": confirmation,
        "eligible_for_keep": baseline_exists and exploration["eligible_for_keep"] and confirmation["eligible_for_keep"],
        "baseline_only": not baseline_exists,
        "trust_boundary": "sealed trusted external harness; no OS isolation or oracle-independence proof",
    }

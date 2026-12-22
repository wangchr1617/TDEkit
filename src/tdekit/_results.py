"""Translate independent search and verification endpoints to the v1 contract."""

from dataclasses import asdict
from math import isfinite

from .occupancy_summary import OccupancyTrial, _wilson_95, scan_damage_probability, summarize_trials


def _damaged(endpoint):
    return endpoint.vacancy_count > 0 and endpoint.excess_atom_count > 0


def _scan(trials, observation_time_fs, threshold):
    if not trials:
        return {"status": "not_requested", "points": [], "clusters": [],
                "upward_brackets_eV": [], "observed_decrease": False, "precision_eV": None,
                "precision_reason": "no_verification_trials"}
    scan, = scan_damage_probability(trials, observation_time_fs=observation_time_fs,
                                    damaged=_damaged, threshold_probability=threshold)
    summaries = summarize_trials(trials, observation_time_fs=observation_time_fs)
    by_energy = {entry.energy_ev: entry for entry in summaries}
    points, clusters = [], []
    for item in scan.points:
        point = asdict(item)
        point["energy_eV"] = point.pop("energy_ev")
        point["missing_repeats"] = list(item.missing_repeats)
        if item.wilson_95 is None:
            point["probability_reason"] = point["wilson_95_reason"] = "no_valid_repeats"
            point["meets_p_threshold_reason"] = "no_valid_repeats"
        else:
            point["wilson_95"] = list(item.wilson_95)
        summary = by_energy[item.energy_ev]
        point["meets_p_threshold"] = (None if item.probability is None
                                      else item.probability >= threshold)
        counts = {}
        for key in ("vacancies", "excess_atoms", "overoccupied_sites", "antisites"):
            counts[key] = asdict(getattr(summary, key))
            if summary.n_valid < 2:
                counts[key]["sample_sd_reason"] = "fewer_than_two_valid_repeats"
            if not summary.n_valid:
                counts[key]["mean_reason"] = "no_valid_repeats"
        point["occupancy"] = counts
        cluster = {"energy_eV": item.energy_ev, "n_clustered": summary.n_clustered,
                   "histogram": summary.cluster_histogram}
        if summary.cluster_histogram is None:
            cluster["histogram_reason"] = "no_clustered_endpoints"
        clusters.append(cluster)
        points.append(point)
    missing = any(p.missing_repeats for p in scan.points)
    brackets = [list(pair) for pair in scan.upward_brackets_ev]
    widths = [hi - lo for lo, hi in brackets]
    crossing = ("single_point" if len(points) == 1 else "no_crossing" if not brackets
                else "multiple_crossings" if len(brackets) > 1 else "crossed")
    result = {"points": points, "clusters": clusters, "upward_brackets_eV": brackets,
              "bracket_widths_eV": widths, "precision_eV": widths[0] if len(widths) == 1 else None,
              "observed_decrease": scan.observed_decrease, "has_missing": missing,
              "crossing_status": crossing, "status": "incomplete" if missing else crossing}
    if len(widths) != 1:
        result["precision_reason"] = "no_unique_upward_bracket"
    return result


def summarize_job(job, completed, validation):
    config, time = job.config, job.times_fs[-1]
    groups = {}
    for trial in job.trials:
        endpoint = completed[trial][0] if trial in completed else None
        groups.setdefault((trial.direction_id, trial.stage), []).append(
            OccupancyTrial(trial.energy_eV, trial.direction_id, trial.repeat_id, endpoint)
        )
    directions = []
    for item in job.directions:
        def scan(stage):
            return _scan(groups.get((item["direction_id"], stage), []), time, config["p_threshold"])
        directions.append({**item, **scan("search"), "verification": scan("verify")})
    result = {
        "schema_version": 1, "kind": "tde_summary", "engine": config["engine"],
        "mode": config["mode"], "recoil_mode": config["recoil_mode"],
        "status": "complete" if len(completed) == len(job.trials) else "incomplete",
        "input_sha256": job.input_sha256, "sources": job.sources, **validation,
        "p_threshold": config["p_threshold"], "observation_time_fs": time,
        "sample_times_fs": list(job.times_fs), "cluster_cutoff_A": config["cluster_cutoff_A"],
        "damage_criterion": "vacancy_count > 0 and excess_atom_count > 0",
        "sampling": config["sampling"], "paired_across_points": config["sampling"] == "paired",
        "n_planned": len(job.trials), "n_completed": len(completed),
        "directions": directions,
        "records": [completed[t][1] for t in job.trials if t in completed],
    }
    result["credibility"] = assess_credibility(result)
    # Receipt flags qualify the potential. This flag describes the TDE inference.
    result["exploratory"] = result["credibility"]["exploratory"]
    return result


def _supported_bracket(stage, threshold):
    points = stage["points"]
    if not points:
        return None, "not_requested"
    values = []
    for point in points:
        n, k, energy = point["n_valid"], point["n_damaged"], point["energy_eV"]
        if (type(n) is not int or type(k) is not int or not 0 <= k <= n
                or type(energy) not in (int, float) or not isfinite(energy)
                or energy < 0 or (values and energy <= values[-1][0])):
            raise ValueError("Invalid counts or energy grid")
        if not n or point["missing_repeats"]:
            return None, "missing_repeats"
        values.append((energy, k / n, _wilson_95(k, n)))
    pairs = list(zip(values, values[1:]))
    if any(a[1] > b[1] for a, b in pairs):
        return None, "observed_decrease"
    for low, high in pairs:
        if low[1] < threshold <= high[1]:
            if low[2][1] < threshold < high[2][0]:
                return [low[0], high[0]], None
            return None, "pointwise_intervals_unresolved"
    return None, "no_crossing"


def assess_credibility(summary):
    """Describe statistical support in a verified v1 summary, never award a TDE.

    A strict descriptive screen only. Pointwise Wilson intervals cannot establish
    a simultaneous confidence interval, independent sampling or physical validity.
    """
    threshold = summary["p_threshold"]
    if (summary["kind"] != "tde_summary" or summary["schema_version"] != 1
            or type(threshold) not in (float, int) or not 0 < threshold <= 1
            or not summary["directions"]):
        raise ValueError("Expected a v1 summary with threshold and directions")
    reasons = []
    if summary["status"] != "complete" or summary["n_completed"] != summary["n_planned"]:
        reasons.append("incomplete")
    details = []
    for direction in summary["directions"]:
        search, first = _supported_bracket(direction, threshold)
        verify, second = _supported_bracket(direction["verification"], threshold)
        issues = [f"{stage}_{why}" for stage, why in (("search", first), ("verify", second)) if why]
        if search and verify and max(search[0], verify[0]) >= min(search[1], verify[1]):
            issues.append("inconsistent_brackets")
        reasons.extend(issues)
        details.append({"direction_id": direction["direction_id"], "reasons": issues,
                        "search_supported_bracket_eV": search, "verify_supported_bracket_eV": verify})
    statistical = not reasons
    for field in ("md_validated", "irradiation_validated"):
        if summary[field] is not True:
            reasons.append(f"{field.removesuffix('_validated')}_unvalidated")
    reasons.extend(["time_step_duration_cell_convergence_unverified",
                    "direction_coverage_unverified", "defect_persistence_unverified",
                    "thermal_independence_unverified"])
    return {"statistical_support": statistical, "directions": details,
            "precision_meaning": "sampled_bracket_width", "interval_scope": "pointwise_probability",
            "converged": None, "threshold_established": False, "exploratory": True,
            "reasons": list(dict.fromkeys(reasons))}

"""Translate independent search and verification endpoints to the v1 contract."""

from dataclasses import asdict

from .occupancy_summary import OccupancyTrial, scan_damage_probability, summarize_trials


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
    return {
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

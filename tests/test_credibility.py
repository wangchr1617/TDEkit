"""Pointwise support is independent of the model and still cannot prove a TDE."""

import unittest

from tdekit import assess_credibility


def scan(counts, n, offset=0):
    return {"points": [{"energy_eV": offset+i, "n_valid": n, "n_damaged": k, "missing_repeats": []}
                       for i, k in enumerate(counts)]}


def assess(search, verify, qualified=False):
    return assess_credibility({
        "kind": "tde_summary", "schema_version": 1, "p_threshold": 0.5,
        "status": "complete", "n_completed": 40, "n_planned": 40,
        "directions": [{"direction_id": "x", **search, "verification": verify}],
        "md_validated": qualified, "irradiation_validated": qualified,
    })


class CredibilityTests(unittest.TestCase):
    def test_support_never_confers_physical_validity(self):
        good = scan([0, 10], 10)
        for qualified in (False, True):
            result = assess(good, good, qualified)
            self.assertTrue(result["statistical_support"])
            self.assertIn("defect_persistence_unverified", result["reasons"])
            self.assertIsNone(result["converged"])
            self.assertTrue(result["exploratory"])
            self.assertFalse(result["threshold_established"])

    def test_reject_nonmonotone_missing_and_indeterminate_intervals(self):
        good = scan([0, 10], 10)
        missing = scan([0, 10], 10)
        missing["points"][1]["missing_repeats"] = ["b"]
        for test, expected in (
            (scan([0, 1], 1), "verify_pointwise_intervals_unresolved"),
            (scan([0, 0], 1), "verify_no_crossing"),
            (scan([0, 1, 0], 1), "verify_observed_decrease"),
            (scan([], 0), "verify_not_requested"),
            (missing, "verify_missing_repeats"),
            (scan([0, 10], 10, 1), "inconsistent_brackets"),
        ):
            result = assess(good, test, True)
            self.assertFalse(result["statistical_support"])
            self.assertIn(expected, result["reasons"])
        with self.assertRaises(ValueError):
            assess(scan([0, 11], 10), good)

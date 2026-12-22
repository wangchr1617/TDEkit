import unittest

import numpy as np

from tdekit.local_forces import compare_local_forces


class LocalForceComparisonTests(unittest.TestCase):
    def setUp(self):
        self.reference = np.array([[1., 2., 3.], [4., 5., 6.]])
        self.comparison = np.array([[4., 5.25, 6.], [8., 8., 8.], [1.125, 2., 3.]])

    def compare(self, **overrides):
        args = dict(reference_forces=self.reference, comparison_forces=self.comparison,
                    reference_ids=[10, 20], comparison_ids=[20, 99, 10],
                    site_ids=[20, 10], component_rmse_limit=0.15,
                    vector_difference_limit=0.125)
        return compare_local_forces(**{**args, **overrides})

    def test_matches_source_ids_and_applies_two_independent_limits(self):
        result = self.compare()
        self.assertAlmostEqual(result.component_rmse, (0.078125 / 6) ** 0.5)
        self.assertTrue(result.aggregate_pass)
        self.assertEqual([site.site_id for site in result.sites], [20, 10])
        self.assertEqual([(s.reference_index, s.comparison_index) for s in result.sites],
                         [(1, 0), (0, 2)])
        self.assertEqual([site.difference for site in result.sites],
                         [(0., 0.25, 0.), (0.125, 0., 0.)])
        self.assertEqual([site.vector_difference for site in result.sites], [0.25, 0.125])
        self.assertEqual([site.passes for site in result.sites], [False, True])
        self.assertEqual(result.accepted_site_ids, (10,))
        stricter = self.compare(component_rmse_limit=0.1)
        self.assertFalse(stricter.aggregate_pass)
        self.assertTrue(stricter.sites[1].passes)
        self.assertEqual(stricter.accepted_site_ids, ())

    def test_rejects_ambiguous_or_missing_sites_and_invalid_values(self):
        examples = [
            ({"comparison_ids": [20, 20, 10]}, "unique"),
            ({"site_ids": [10, 10]}, "unique"),
            ({"site_ids": [99]}, "missing"),
            ({"site_ids": []}, "nonempty"),
            ({"reference_ids": [10., 20.]}, "integer"),
            ({"reference_ids": [True, 20]}, "integer"),
            ({"reference_ids": [10]}, "shape"),
            ({"reference_forces": [[1., 2., 3.], [0., np.nan, 0.]]}, "finite"),
            ({"vector_difference_limit": -1}, "nonnegative"),
            ({"component_rmse_limit": np.inf}, "finite"),
        ]
        for overrides, message in examples:
            with self.subTest(overrides=overrides), self.assertRaisesRegex(ValueError, message):
                self.compare(**overrides)

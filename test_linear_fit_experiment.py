import csv
import random
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from linear_fit_experiment import (
    generate_data,
    gradient_descent,
    least_squares,
    model_rmse,
    ransac,
    run,
)


class LinearFitExperimentTests(unittest.TestCase):
    def test_paired_scenarios_keep_original_points(self):
        baseline, _ = generate_data(80, 0.6, 0, random.Random(42))
        contaminated, outliers = generate_data(80, 0.6, 0.3, random.Random(42))
        self.assertEqual(len(outliers), 24)
        for index in range(80):
            if index not in outliers:
                self.assertEqual(baseline[index], contaminated[index])

    def test_gradient_descent_matches_analytic_least_squares(self):
        points, _ = generate_data(80, 0.6, 0.3, random.Random(42))
        analytic = least_squares(points)
        numeric, history = gradient_descent(points)
        self.assertAlmostEqual(analytic.intercept, numeric.intercept, places=9)
        self.assertAlmostEqual(analytic.slope, numeric.slope, places=9)
        self.assertLess(history[-1], history[0])

    def test_ransac_recovers_line_when_one_point_is_extreme(self):
        points = [(float(x), 1 + 1.1 * x) for x in range(20)]
        points[-1] = (19.0, 100.0)
        ordinary = least_squares(points)
        robust, consensus = ransac(points, 0.1, random.Random(42))
        self.assertGreater(model_rmse(ordinary, points), 2)
        self.assertAlmostEqual(robust.intercept, 1.0, places=9)
        self.assertAlmostEqual(robust.slope, 1.1, places=9)
        self.assertEqual(consensus, 19)

    def test_outputs_have_expected_rows_and_valid_svg(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            scenarios = run(20, [0.2, 0.6], [0, 0.2], 42, output)
            self.assertEqual(len(scenarios), 4)
            with (output / "data.csv").open(encoding="utf-8-sig", newline="") as file:
                self.assertEqual(len(list(csv.DictReader(file))), 80)
            with (output / "metrics.csv").open(encoding="utf-8-sig", newline="") as file:
                self.assertEqual(len(list(csv.DictReader(file))), 12)
            for name in ("fits.svg", "model_error.svg", "gd_convergence.svg"):
                self.assertTrue(ET.parse(output / name).getroot().tag.endswith("svg"))


if __name__ == "__main__":
    unittest.main()

"""Reproducible straight-line fitting experiment using only the standard library."""

from __future__ import annotations

import argparse
import csv
import math
import random
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path


TRUE_INTERCEPT = 1.0
TRUE_SLOPE = 1.1
COLORS = {"OLS": "#1976b5", "GD": "#18a7a1", "RANSAC": "#ef7d22"}
SVG_NS = "http://www.w3.org/2000/svg"
ET.register_namespace("", SVG_NS)


@dataclass(frozen=True)
class Line:
    intercept: float
    slope: float

    def predict(self, x: float) -> float:
        return self.intercept + self.slope * x


@dataclass(frozen=True)
class Scenario:
    noise: float
    outlier_ratio: float
    points: list[tuple[float, float]]
    outliers: set[int]
    fits: dict[str, Line]
    gd_history: list[float]
    consensus_size: int


def generate_data(
    count: int, noise: float, outlier_ratio: float, rng: random.Random
) -> tuple[list[tuple[float, float]], set[int]]:
    xs = [10.0 * index / (count - 1) for index in range(count)]
    points = [(x, TRUE_INTERCEPT + TRUE_SLOPE * x + rng.gauss(0, noise)) for x in xs]
    order = list(range(count))
    rng.shuffle(order)
    shifts = [rng.choice((-1, 1)) * rng.uniform(5.0, 10.0) for _ in range(count)]
    outliers = set(order[:round(count * outlier_ratio)])
    for index in outliers:
        x, y = points[index]
        points[index] = (x, y + shifts[index])
    return points, outliers


def least_squares(points: list[tuple[float, float]]) -> Line:
    if len(points) < 2:
        raise ValueError("At least two points are required")
    mean_x = sum(x for x, _ in points) / len(points)
    mean_y = sum(y for _, y in points) / len(points)
    denominator = sum((x - mean_x) ** 2 for x, _ in points)
    if denominator == 0:
        raise ValueError("All x values are identical")
    slope = sum((x - mean_x) * (y - mean_y) for x, y in points) / denominator
    return Line(mean_y - slope * mean_x, slope)


def mse(points: list[tuple[float, float]], line: Line) -> float:
    return sum((line.predict(x) - y) ** 2 for x, y in points) / len(points)


def gradient_descent(
    points: list[tuple[float, float]], steps: int = 120, rate: float = 0.15
) -> tuple[Line, list[float]]:
    """Minimize the same MSE as least_squares, with standardized x coordinates."""
    mean_x = sum(x for x, _ in points) / len(points)
    scale = math.sqrt(sum((x - mean_x) ** 2 for x, _ in points) / len(points))
    if scale == 0:
        raise ValueError("All x values are identical")
    standardized = [((x - mean_x) / scale, y) for x, y in points]
    intercept, slope = 0.0, 0.0
    history = []
    for step in range(steps + 1):
        residuals = [(intercept + slope * x - y, x) for x, y in standardized]
        history.append(sum(error * error for error, _ in residuals) / len(points))
        if step == steps:
            break
        gradient_intercept = 2 * sum(error for error, _ in residuals) / len(points)
        gradient_slope = 2 * sum(error * x for error, x in residuals) / len(points)
        intercept -= rate * gradient_intercept
        slope -= rate * gradient_slope
    return Line(intercept - slope * mean_x / scale, slope / scale), history


def ransac(
    points: list[tuple[float, float]], noise: float, rng: random.Random, trials: int = 400
) -> tuple[Line, int]:
    """Select a two-point consensus, then refit least squares to its inliers."""
    threshold = max(0.35, 2.5 * noise)
    best_indices: list[int] = []
    best_error = math.inf
    for _ in range(trials):
        first, second = rng.sample(range(len(points)), 2)
        x1, y1 = points[first]
        x2, y2 = points[second]
        if x1 == x2:
            continue
        slope = (y2 - y1) / (x2 - x1)
        candidate = Line(y1 - slope * x1, slope)
        indices = [
            index for index, (x, y) in enumerate(points)
            if abs(candidate.predict(x) - y) <= threshold
        ]
        error = sum((candidate.predict(points[i][0]) - points[i][1]) ** 2 for i in indices)
        mean_error = error / len(indices) if indices else math.inf
        if len(indices) > len(best_indices) or (
            len(indices) == len(best_indices) and mean_error < best_error
        ):
            best_indices, best_error = indices, mean_error
    if len(best_indices) < 2:
        raise RuntimeError("RANSAC could not find two inliers")
    return least_squares([points[index] for index in best_indices]), len(best_indices)


def model_rmse(line: Line, points: list[tuple[float, float]]) -> float:
    return math.sqrt(
        sum((line.predict(x) - TRUE_INTERCEPT - TRUE_SLOPE * x) ** 2 for x, _ in points)
        / len(points)
    )


def element(parent: ET.Element, tag: str, **attributes: object) -> ET.Element:
    return ET.SubElement(
        parent, f"{{{SVG_NS}}}{tag}", {key.replace("_", "-"): str(value) for key, value in attributes.items()}
    )


def label(parent: ET.Element, x: float, y: float, value: str, **attributes: object) -> None:
    node = element(parent, "text", x=f"{x:.1f}", y=f"{y:.1f}", **attributes)
    node.text = value


def svg_root(width: int, height: int, title: str) -> ET.Element:
    root = ET.Element(f"{{{SVG_NS}}}svg", width=str(width), height=str(height), viewBox=f"0 0 {width} {height}")
    element(root, "rect", x=0, y=0, width=width, height=height, fill="white")
    label(root, width / 2, 35, title, text_anchor="middle", font_size=22, font_weight="bold", fill="#172a35")
    return root


def save_svg(root: ET.Element, path: Path) -> None:
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def plot_area(
    root: ET.Element, x: float, y: float, width: float, height: float,
    x_range: tuple[float, float], y_range: tuple[float, float],
    title: str, x_ticks: list[float], y_ticks: list[float],
) -> tuple[object, object]:
    left, top, plot_width, plot_height = x + 48, y + 30, width - 62, height - 70
    x_map = lambda value: left + (value - x_range[0]) / (x_range[1] - x_range[0]) * plot_width
    y_map = lambda value: top + plot_height - (value - y_range[0]) / (y_range[1] - y_range[0]) * plot_height
    label(root, x + width / 2, y + 17, title, text_anchor="middle", font_size=14, fill="#172a35")
    for tick in x_ticks:
        px = x_map(tick)
        element(root, "line", x1=f"{px:.1f}", y1=top, x2=f"{px:.1f}", y2=top + plot_height, stroke="#e8edf0")
        label(root, px, top + plot_height + 20, f"{tick:g}", text_anchor="middle", font_size=11, fill="#52636b")
    for tick in y_ticks:
        py = y_map(tick)
        element(root, "line", x1=left, y1=f"{py:.1f}", x2=left + plot_width, y2=f"{py:.1f}", stroke="#e8edf0")
        label(root, left - 8, py + 4, f"{tick:g}", text_anchor="end", font_size=11, fill="#52636b")
    element(root, "rect", x=left, y=top, width=plot_width, height=plot_height, fill="none", stroke="#9eacb3")
    return x_map, y_map


def polyline(root: ET.Element, coordinates: list[tuple[float, float]], color: str, width: float = 2, dash: str = "") -> None:
    attributes: dict[str, object] = {
        "points": " ".join(f"{x:.1f},{y:.1f}" for x, y in coordinates),
        "fill": "none", "stroke": color, "stroke_width": width,
    }
    if dash:
        attributes["stroke_dasharray"] = dash
    element(root, "polyline", **attributes)


def legend(root: ET.Element, x: float, y: float, items: list[tuple[str, str, str]]) -> None:
    for index, (name, color, dash) in enumerate(items):
        position = x + index * 155
        polyline(root, [(position, y), (position + 23, y)], color, 2.5, dash)
        label(root, position + 29, y + 4, name, font_size=12, fill="#243741")


def fit_chart(scenarios: list[Scenario], noises: list[float], ratios: list[float], output: Path) -> None:
    cell_width, cell_height = 390, 265
    width, height = 65 + len(ratios) * cell_width, 95 + len(noises) * cell_height
    root = svg_root(width, height, "Line fits across noise and outlier settings")
    legend(root, 75, 61, [("True line", "#283b46", ""), ("OLS", COLORS["OLS"], ""),
                       ("Gradient descent", COLORS["GD"], "6,4"), ("RANSAC", COLORS["RANSAC"], "")])
    for index, scenario in enumerate(scenarios):
        row, column = divmod(index, len(ratios))
        all_y = [y for _, y in scenario.points] + [line.predict(x) for line in scenario.fits.values() for x in (0, 10)]
        low = min(min(all_y), TRUE_INTERCEPT) - 0.8
        high = max(max(all_y), TRUE_INTERCEPT + 10 * TRUE_SLOPE) + 0.8
        x_map, y_map = plot_area(root, 28 + column * cell_width, 75 + row * cell_height,
                                 cell_width, cell_height - 5, (0, 10), (low, high),
                                 f"sigma={scenario.noise:g}, outliers={scenario.outlier_ratio:.0%}",
                                 [0, 2, 4, 6, 8, 10], [])
        for point_index, (x, y) in enumerate(scenario.points):
            element(root, "circle", cx=f"{x_map(x):.1f}", cy=f"{y_map(y):.1f}", r=2.9,
                    fill="#ef7d22" if point_index in scenario.outliers else "#608694", opacity=0.83)
        for line, color, dash in [
            (Line(TRUE_INTERCEPT, TRUE_SLOPE), "#283b46", ""),
            (scenario.fits["OLS"], COLORS["OLS"], ""),
            (scenario.fits["GD"], COLORS["GD"], "6,4"),
            (scenario.fits["RANSAC"], COLORS["RANSAC"], ""),
        ]:
            polyline(root, [(x_map(x), y_map(line.predict(x))) for x in (0, 10)], color, 2.2, dash)
    save_svg(root, output)


def error_chart(scenarios: list[Scenario], noises: list[float], ratios: list[float], output: Path) -> None:
    root = svg_root(1140, 400, "Model RMSE against the noiseless true line")
    by_setting = {(s.noise, s.outlier_ratio): s for s in scenarios}
    for column, method in enumerate(COLORS):
        values = [model_rmse(s.fits[method], s.points) for s in scenarios]
        ceiling = max(0.5, max(values) * 1.15)
        y_ticks = [ceiling * i / 4 for i in range(5)]
        x_max = max(ratios) if max(ratios) > 0 else 1
        x_map, y_map = plot_area(root, 15 + 375 * column, 60, 365, 320,
                                 (0, x_max), (0, ceiling), method,
                                 [], y_ticks)
        # The x axis is expressed as a fraction; labels below show percentages.
        for ratio in ratios:
            label(root, x_map(ratio), 356, f"{ratio:.0%}", text_anchor="middle", font_size=11, fill="#52636b")
        for noise_index, noise in enumerate(noises):
            color = ("#2276a5", "#d3772d", "#7a5bb4", "#4d8c64", "#c34f60")[noise_index % 5]
            coordinates = [(x_map(ratio), y_map(model_rmse(by_setting[(noise, ratio)].fits[method], by_setting[(noise, ratio)].points))) for ratio in ratios]
            polyline(root, coordinates, color, 2)
            for px, py in coordinates:
                element(root, "circle", cx=f"{px:.1f}", cy=f"{py:.1f}", r=3.8, fill=color)
            label(root, 37 + 375 * column + noise_index * 65, 77, f"sigma={noise:g}", font_size=10, fill=color)
    save_svg(root, output)


def convergence_chart(scenarios: list[Scenario], noises: list[float], ratios: list[float], output: Path) -> None:
    root = svg_root(850, 390, "Gradient descent: MSE versus iteration")
    chosen = [s for s in scenarios if s.outlier_ratio == max(ratios)]
    log_values = [math.log10(max(value, 1e-12)) for s in chosen for value in s.gd_history]
    low, high = math.floor(min(log_values)), math.ceil(max(log_values))
    if low == high:
        high += 1
    x_map, y_map = plot_area(root, 30, 60, 780, 305, (0, len(chosen[0].gd_history) - 1),
                             (low, high), f"Outlier ratio: {max(ratios):.0%}",
                             [0, 20, 40, 60, 80, 100, 120], list(range(low, high + 1)))
    for index, scenario in enumerate(chosen):
        color = ("#2276a5", "#d3772d", "#7a5bb4", "#4d8c64", "#c34f60")[index % 5]
        polyline(root, [(x_map(i), y_map(math.log10(max(value, 1e-12)))) for i, value in enumerate(scenario.gd_history)], color)
        label(root, 130 + index * 145, 88, f"sigma={scenario.noise:g}", font_size=12, fill=color)
    label(root, 425, 383, "Iteration", text_anchor="middle", font_size=12, fill="#52636b")
    label(root, 28, 55, "log10(MSE)", font_size=12, fill="#52636b")
    save_svg(root, output)


def write_csv(scenarios: list[Scenario], output: Path) -> None:
    with (output / "data.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["noise_sigma", "outlier_ratio", "point_index", "x", "y", "is_outlier"])
        for scenario in scenarios:
            for index, (x, y) in enumerate(scenario.points):
                writer.writerow([scenario.noise, scenario.outlier_ratio, index, x, y, int(index in scenario.outliers)])
    with (output / "metrics.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["noise_sigma", "outlier_ratio", "method", "intercept", "slope", "observed_mse", "model_rmse", "ransac_consensus"])
        for scenario in scenarios:
            for method, line in scenario.fits.items():
                writer.writerow([scenario.noise, scenario.outlier_ratio, method, line.intercept, line.slope,
                                 mse(scenario.points, line), model_rmse(line, scenario.points),
                                 scenario.consensus_size if method == "RANSAC" else ""])
    with (output / "gd_convergence.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["noise_sigma", "outlier_ratio", "iteration", "observed_mse"])
        for scenario in scenarios:
            for iteration, value in enumerate(scenario.gd_history):
                writer.writerow([scenario.noise, scenario.outlier_ratio, iteration, value])


def run(count: int, noises: list[float], ratios: list[float], seed: int, output: Path) -> list[Scenario]:
    if count < 2 or any(noise < 0 for noise in noises) or any(not 0 <= ratio < 1 for ratio in ratios):
        raise ValueError("samples must be >= 2, noise >= 0, and outlier ratios in [0, 1)")
    if not noises or not ratios:
        raise ValueError("Provide at least one noise level and outlier ratio")
    output.mkdir(parents=True, exist_ok=True)
    scenarios = []
    for noise in noises:
        for ratio in ratios:
            points, outliers = generate_data(count, noise, ratio, random.Random(seed))
            gd, history = gradient_descent(points)
            robust, consensus = ransac(points, noise, random.Random(seed + 1))
            scenarios.append(Scenario(noise, ratio, points, outliers,
                                      {"OLS": least_squares(points), "GD": gd, "RANSAC": robust},
                                      history, consensus))
    write_csv(scenarios, output)
    fit_chart(scenarios, noises, ratios, output / "fits.svg")
    error_chart(scenarios, noises, ratios, output / "model_error.svg")
    convergence_chart(scenarios, noises, ratios, output / "gd_convergence.svg")
    return scenarios


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=80)
    parser.add_argument("--noise-levels", type=float, nargs="+", default=[0.2, 0.6, 1.2])
    parser.add_argument("--outlier-ratios", type=float, nargs="+", default=[0.0, 0.1, 0.3])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    scenarios = run(args.samples, args.noise_levels, args.outlier_ratios, args.seed, args.output)
    print(f"Created {len(scenarios)} scenarios in {args.output.resolve()}")
    print("True line: y = 1.0 + 1.1x")
    print("sigma  outliers  OLS RMSE  GD RMSE  RANSAC RMSE  |OLS-GD| slope")
    for scenario in scenarios:
        ols, gd, robust = (scenario.fits[name] for name in ("OLS", "GD", "RANSAC"))
        print(f"{scenario.noise:5.2f}  {scenario.outlier_ratio:7.0%}  "
              f"{model_rmse(ols, scenario.points):8.3f}  "
              f"{model_rmse(gd, scenario.points):7.3f}  "
              f"{model_rmse(robust, scenario.points):11.3f}  "
              f"{abs(ols.slope - gd.slope):.2e}")


if __name__ == "__main__":
    main()

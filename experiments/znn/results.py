"""Build CSV, PNG and HTML comparisons for the three matched ZNN runs."""

import csv
import json
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import chain, product
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
UPDATES = 10_000
EXAMPLES = UPDATES * 512
LOG_STEPS = [10, 50, *range(100, UPDATES + 1, 100)]
TRAINED_HZ = (2, 3, 4, 5, 6, 7, 8)
FREQUENCIES = TRAINED_HZ + (2.5, 3.5, 4.5, 5.5, 6.5, 7.5)
TRIAL = FREQUENCIES.index(5)
REPLAY_CASES = set(product(("best", "latest"), ("clean", "evaluation", "training")))
SUMMARY_CASES = (("best", "evaluation"), ("latest", "clean"), ("latest", "evaluation"))

DARK = "#152e3a"
MUTED = "#475e68"


@dataclass(frozen=True)
class Method:
    key: str
    label: str
    directory: str
    color: str
    linestyle: str | tuple = "-"


METHODS = (
    Method("bptt", "BPTT", "continuation/bptt", "#057565"),
    Method("hebb", "Hebbian", "positive_retry/hebb", "#bd481c"),
    Method("anti", "Anti-Hebbian", "run/anti", "#8553a7", (0, (4, 2))),
)


def load_run(results: Path, method: Method) -> tuple[list[dict], dict]:
    """Prefer resumed BPTT when complete, otherwise use the original run."""
    folder = results / method.directory
    if method.key == "bptt" and not (folder / "test.json").exists():
        folder = results / "run/bptt"

    with (folder / "metrics.jsonl").open(encoding="utf-8") as stream:
        history = [json.loads(line) for line in stream]
    test = json.loads((folder / "test.json").read_text(encoding="utf-8"))

    if [row["step"] for row in history] != LOG_STEPS:
        raise ValueError(f"{folder}: incomplete or out-of-order training history")
    if (
        (test["steps"], test["examples"]) != (UPDATES, EXAMPLES)
        or history[-1]["examples"] != EXAMPLES
    ):
        raise ValueError(f"{folder}: expected {UPDATES} updates and {EXAMPLES} examples")
    best = min(history, key=lambda row: row["rmse"])
    if test["selected"] != best["step"]:
        raise ValueError(f"{folder}: selected checkpoint differs from validation minimum")
    return history, test


def load_replays(results: Path) -> list[dict]:
    rows = []
    for name in ("cpu_check.json", "final_cpu_check.json"):
        rows.extend(json.loads((results / name).read_text(encoding="utf-8")))
    if len({(row["seed"], row["repeats"]) for row in rows}) != 1:
        raise ValueError("CPU replays must share a seed and repeat count")
    return rows


def validate_replays(method: Method, rows: list[dict], selected: int) -> None:
    cases = {(row["checkpoint"], row["condition"]) for row in rows}
    if cases != REPLAY_CASES or len(rows) != len(REPLAY_CASES):
        raise ValueError(f"{method.label}: expected one replay per checkpoint and noise condition")
    for row in rows:
        expected = selected if row["checkpoint"] == "best" else UPDATES
        if row["step"] != expected:
            raise ValueError(f"{method.label}: expected {row['checkpoint']} replay at step {expected}")
        if len(row["per_hz"]) != len(FREQUENCIES):
            raise ValueError(f"{method.label}: expected {len(FREQUENCIES)} tempo scores")


def score_row(method: Method, history: list[dict], test: dict, replays: list[dict]) -> dict:
    """Combine the validation-selected GPU test with matched CPU replay scores."""
    scores = test["test"]
    row = {
        "method": method.label,
        "updates": test["steps"],
        "examples": test["examples"],
        "selected_update": test["selected"],
        "last_validation_rmse": history[-1]["rmse"],
        "test_rmse": scores["rmse"],
        "test_continuation_rmse": scores["continuation"],
        "test_unseen_rmse": scores["heldout"],
        "test_late_std": scores["late_std"],
    }
    by_case = {(r["checkpoint"], r["condition"]): r for r in replays}
    for checkpoint, condition in SUMMARY_CASES:
        replay = by_case[checkpoint, condition]
        for metric in ("full", "continuation", "heldout"):
            row[f"{checkpoint}_{condition}_{metric}"] = replay[metric]
    return row


def frequency_rows(method: Method, replay: dict) -> Iterator[dict]:
    for hz, error in zip(FREQUENCIES, replay["per_hz"], strict=True):
        yield {
            "method": method.label,
            "checkpoint": replay["checkpoint"],
            "update": replay["step"],
            "nominal_hz": hz,
            "trained": hz in TRAINED_HZ,
            "condition": replay["condition"],
            "continuation_rmse": error,
        }


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_trial(ax, traces: dict, title: str, limits: tuple) -> None:
    end_ms = 1000 + traces["onsets"][TRIAL] * 1000
    ax.axvspan(end_ms, 2000, color="#eaf3f1")
    ax.axvline(end_ms, color="#769a95", lw=1, ls="--")
    for method in METHODS:
        ax.plot(
            traces[method.key][:, TRIAL], color=method.color, lw=2.2,
            label=method.label, ls=method.linestyle,
        )
    ax.plot(
        traces["target"][:, TRIAL], color="#182a35", lw=1.5,
        ls=(0, (2, 3)), label="Target", zorder=5,
    )
    ax.set(xlim=(0, 2000), ylim=limits, yticks=[0, .5, 1])
    ax.set_xticks([0, 500, 1000, 1500, 2000], ["0", "0.5", "1.0", "1.5", "2.0 s"])
    ax.set_ylabel("Output", color=MUTED)
    ax.set_title(title, loc="left", weight="bold", size=11.5, color=DARK, pad=9)


def plot_validation(ax, histories: dict) -> None:
    peak = 0
    for method in METHODS:
        records = histories[method.key]
        examples = np.array([r["examples"] for r in records]) / 1e6
        errors = [r["continuation"] for r in records]
        peak = max(peak, max(errors))
        ax.plot(examples, errors, color=method.color, lw=1.8, ls=method.linestyle)

    ax.set(xlim=(0, EXAMPLES / 1e6), ylim=(0, max(.5, peak * 1.06)))
    ax.set_xticks([0, 1, 2, 3, 4, 5.12])
    ax.set_ylabel("RMSE", color=MUTED)
    ax.set_xlabel("Training examples (millions)", color=MUTED)
    ax.set_title(
        "Validation error after the clicks stop", loc="left",
        weight="bold", color=DARK, size=12, pad=7,
    )


def save_comparison(path: Path, histories, best, latest) -> None:
    # A standalone figure avoids changing the caller's pyplot backend or registry.
    from matplotlib.figure import Figure

    fig = Figure(figsize=(10.8, 9), dpi=140)
    axes = fig.subplots(3, 1)
    fig.subplots_adjust(left=.082, right=.956, top=.847, bottom=.105, hspace=.58)
    fig.text(.038, .949, "Keeping the beat after the clicks stop", fontsize=19,
             weight="bold", color=DARK)
    fig.text(.038, .907, "5.12 million examples per method   /   Same 5 Hz test trial, "
             "with noise off   /   Shading marks the cue alone", size=10.5, color=MUTED)

    signals = [data[m.key][:, TRIAL] for data in (best, latest) for m in METHODS]
    limits = (min(-.09, np.min(signals) - .04), max(1.11, np.max(signals) + .04))
    plot_trial(axes[0], best, "Lowest validation error for each method", limits)
    plot_trial(axes[1], latest, "Final weights after 10,000 updates", limits)
    axes[0].legend(loc="lower right", bbox_to_anchor=(1.02, 1.025), ncol=4,
                   borderpad=.1, frameon=False, fontsize=9, columnspacing=1.1)
    plot_validation(axes[2], histories)
    for ax in axes:
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5, labelsize=9, colors=MUTED)
        ax.grid(axis="y", lw=.7, color="#d6e1e4")
        ax.set_axisbelow(True)

    fig.text(.038, .02, "Lower error is better. The lower panel covers all seven trained "
             "tempos. The two local methods overlap for much of training.", color=MUTED, size=9.5)
    fig.savefig(path, facecolor="white")


def web_traces(arrays: dict) -> dict:
    """Downsample to 2 ms and put each tempo in its own viewer series."""
    return {
        key: np.round(values[::2].T.astype(float), 5).tolist()
        for key, values in arrays.items() if key != "onsets"
    }


def render_viewer(template: str, best, latest, replays) -> str:
    payload = {
        "ms": (latest["onsets"] * 1000).tolist(),
        "latest": web_traces(latest),
        "best": web_traces(best),
        "scores": replays,
    }
    return template.replace("__DATA__", json.dumps(payload, separators=(",", ":"), allow_nan=False))


def main(root: Path = ROOT) -> None:
    results = root / "results"
    replays = load_replays(results)
    histories = {}
    scores, checks, frequencies = [], [], []
    for method in METHODS:
        history, test = load_run(results, method)
        rows = [r for r in replays if r["method"] == method.key]
        validate_replays(method, rows, test["selected"])
        histories[method.key] = history
        scores.append(score_row(method, history, test, rows))
        for row in rows:
            checks.append({k: v for k, v in row.items() if k != "per_hz"})
            frequencies.extend(frequency_rows(method, row))

    with np.load(results / "traces.npz") as archive:
        best = dict(archive)
    with np.load(results / "final_traces.npz") as archive:
        latest = dict(archive)
    for key in ("onsets", "target"):
        if not np.array_equal(best[key], latest[key]):
            raise ValueError(f"Best and latest traces have different {key}")

    template = (root / "viewer.template.html").read_text(encoding="utf-8")
    html = render_viewer(template, best, latest, replays)
    save_comparison(root / "Comparison.png", histories, best, latest)
    write_csv(results / "scores.csv", scores)
    write_csv(results / "curves.csv", list(chain.from_iterable(histories.values())))
    write_csv(results / "per_frequency.csv", frequencies)
    write_csv(results / "independent_tests.csv", checks)
    (root / "Explore.html").write_text(html, encoding="utf-8")
    for row in scores:
        print(row["method"], row)


if __name__ == "__main__":
    main()

import csv
import json

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from analyze_results import (
    ROOT,
    load_upstream_rules,
    load_results,
    validate_pair,
    analyze_model,
    rescue_rate,
    label_rescue_rate,
)


OUT = ROOT / "logs" / "figures"

MODELS = ["llama", "gemma"]

NAMES = {
    "llama": "Llama 3.2 3B",
    "gemma": "Gemma 3 4B",
}

COLORS = {
    "llama": "#0072B2",
    "gemma": "#D55E00",
}

RULE_NAMES = [
    "ci_locus",
    "argmax",
    "latest_tol",
    "cliff",
]

plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "svg.fonttype": "none",
})


def save(fig, name):

    for extension in ["png", "svg"]:

        path = OUT / f"{name}.{extension}"
        fig.savefig(path, bbox_inches="tight", facecolor="white")
        print("Saved:", path.name)

    plt.close(fig)


def percentage_axis(ax):

    ax.set_ylim(0, 1.05)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="y", alpha=0.2)


def plot_accuracy(analyses):

    metrics = [
        ("agent_accuracy", "Agent accuracy"),
        ("exact_step_accuracy", "Exact-step accuracy"),
        ("step_pm1_accuracy", "Within +/-1 step"),
        ("step_pm3_accuracy", "Within +/-3 steps"),
    ]

    fig, axes = plt.subplots(
        2, 2,
        figsize=(10, 7),
        layout="constrained",
    )

    x = list(range(len(RULE_NAMES)))
    width = 0.36

    for ax, (metric, title) in zip(axes.flat, metrics):

        for i, model in enumerate(MODELS):

            values = [
                analyses[model]["rules"][rule][metric]
                for rule in RULE_NAMES
            ]

            offset = (i - 0.5) * width

            ax.bar(
                [p + offset for p in x],
                values,
                width,
                color=COLORS[model],
                label=NAMES[model],
            )

        ax.set_xticks(x, RULE_NAMES, rotation=15)
        ax.set_title(title)
        percentage_axis(ax)

    axes[0, 0].legend(frameon=False)

    save(fig, "01_attribution_accuracy")


def plot_rescue_curves(results):

    fig, axes = plt.subplots(
        3, 2,
        figsize=(11, 9),
        layout="constrained",
        sharey=True,
    )

    for i, ax in enumerate(axes.flat[:5]):

        reference = results["llama"][i]
        label = reference["label_step"]

        ax.axvspan(
            label - 0.2,
            label + 0.2,
            color="gray",
            alpha=0.18,
        )

        for model in MODELS:

            row = results[model][i]
            steps = row["per_step"]

            ax.plot(
                [s["i"] for s in steps],
                [rescue_rate(s) for s in steps],
                marker="o" if model == "llama" else "s",
                linestyle="-" if model == "llama" else "--",
                color=COLORS[model],
                linewidth=1.6,
                markersize=4,
                label=NAMES[model],
            )

            for step in steps:

                if step["k"] != 8:

                    ax.annotate(
                        f"K={step['k']}",
                        (step["i"], rescue_rate(step)),
                        xytext=(5, -12),
                        textcoords="offset points",
                        fontsize=8,
                    )

        steps = reference["per_step"]

        ax.set_xticks(
            [s["i"] for s in steps],
            [
                f"{s['i']}E" if s["env"]
                else str(s["i"])
                for s in steps
            ],
        )

        ax.set_title(f"AG/{i + 1}")
        ax.set_xlabel("Trajectory step")
        ax.set_ylabel("Rescue rate")

        percentage_axis(ax)

    legend_ax = axes.flat[5]
    legend_ax.axis("off")

    handles = [
        Line2D(
            [0], [0],
            color=COLORS[model],
            marker="o" if model == "llama" else "s",
            linestyle="-" if model == "llama" else "--",
            label=NAMES[model],
        )
        for model in MODELS
    ]

    handles.append(
        Line2D(
            [0], [0],
            color="gray",
            alpha=0.5,
            linewidth=8,
            label="Annotated mistake",
        )
    )

    legend_ax.legend(handles=handles, loc="center", frameon=False)

    save(fig, "02_rescue_curves")


def plot_label_rescue(results, analyses):

    fig, ax = plt.subplots(figsize=(9, 4.8), layout="constrained")

    x = list(range(6))
    width = 0.36

    for i, model in enumerate(MODELS):

        values = [
            label_rescue_rate(row)
            for row in results[model]
        ]

        values.append(
            analyses[model]["diagnostics"][
                "mean_label_rescue_rate"
            ]
        )

        bars = ax.bar(
            [p + (i - 0.5) * width for p in x],
            values,
            width,
            color=COLORS[model],
            label=NAMES[model],
        )

        ax.bar_label(
            bars,
            labels=[f"{v:.1%}" for v in values],
            padding=3,
            fontsize=9,
        )

    ax.axvline(4.5, color="gray", linestyle=":")

    ax.set_xticks(
        x,
        [f"AG/{i}" for i in range(1, 6)] + ["Mean"],
    )

    percentage_axis(ax)
    ax.set_ylim(0, 0.35)

    ax.set_ylabel("Annotated-step rescue rate")
    ax.legend(frameon=False)

    save(fig, "03_label_rescue")


def plot_diagnostics(analyses):

    fig, axes = plt.subplots(
        2, 2,
        figsize=(9, 6),
        layout="constrained",
    )

    panels = [
        (
            "CI-gated coverage",
            [
                analyses[m]["rules"]["ci_locus"]["coverage"]
                for m in MODELS
            ],
            True,
        ),
        (
            "Labels rescued at least once",
            [
                analyses[m]["diagnostics"][
                    "labels_with_any_rescue"
                ] / 5
                for m in MODELS
            ],
            True,
        ),
        (
            "Total benchmark runtime (seconds)",
            [
                analyses[m]["diagnostics"][
                    "total_runtime_seconds"
                ]
                for m in MODELS
            ],
            False,
        ),
        (
            "Total realized rollouts",
            [
                analyses[m]["diagnostics"][
                    "total_rollouts"
                ]
                for m in MODELS
            ],
            False,
        ),
    ]

    for ax, (title, values, percent) in zip(axes.flat, panels):

        bars = ax.bar(
            ["Llama", "Gemma"],
            values,
            color=[COLORS[m] for m in MODELS],
            width=0.5,
        )

        labels = [
            f"{v:.0%}" if percent
            else f"{v:g}"
            for v in values
        ]

        ax.bar_label(bars, labels=labels, padding=3)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.2)

        if percent:
            percentage_axis(ax)
        else:
            ax.set_ylim(0, max(values) * 1.2)


    save(fig, "04_diagnostics")


def export_metrics(analyses):

    with (OUT / "metrics.json").open("w") as f:

        json.dump(analyses, f, indent=2)

    with (OUT / "rule_metrics.csv").open("w", newline="") as f:

        fields = [
            "model",
            "rule",
            "n",
            "n_predictions",
            "coverage",
            "agent_accuracy",
            "exact_step_accuracy",
            "step_pm1_accuracy",
            "step_pm3_accuracy",
            "selective_exact_accuracy",
            "mae_on_predictions",
        ]

        writer = csv.DictWriter(f, fieldnames=fields)

        writer.writeheader()

        for model in MODELS:

            for rule, metrics in analyses[model]["rules"].items():

                writer.writerow({
                    "model": model,
                    "rule": rule,
                    **{
                        field: metrics[field]
                        for field in fields[2:]
                    },
                })


def main():

    OUT.mkdir(parents=True, exist_ok=True)
    rules = load_upstream_rules()

    results = {
        model: load_results(
            ROOT / "raw_outputs", model
        )
        for model in MODELS
    }

    validate_pair(results["llama"], results["gemma"])

    analyses = {
        model: analyze_model(
            results[model], rules
        )
        for model in MODELS
    }

    plot_accuracy(analyses)
    plot_rescue_curves(results)
    plot_label_rescue(results, analyses)
    plot_diagnostics(analyses)

    export_metrics(analyses)

    print("\nFigures and metrics saved to:")
    print(OUT)


if __name__ == "__main__":
    main()
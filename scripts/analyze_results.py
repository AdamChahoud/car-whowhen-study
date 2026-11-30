import argparse
import importlib.util
import json

from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parents[1]

EXPECTED_IDS = {f"Algorithm-Generated/{i}" for i in range(1, 6)}


def load_upstream_rules():

    path = ROOT / "upstream" / "car" / "scripts" / "whowhen_report.py"

    spec = importlib.util.spec_from_file_location("upstream_whowhen_report", path)

    if spec is None or spec.loader is None:
        raise ImportError("Cannot load upstream reporting rules")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module.RULES


def load_results(results_dir, model):

    path = results_dir / model / "results.jsonl"

    rows = [
        json.loads(line)
        for line in path.read_text().splitlines()
        if line.strip()
    ]

    # Preserve the upstream last-attempt semantics.
    latest = {row["instance_id"]: row for row in rows}

    if set(latest) != EXPECTED_IDS:
        raise ValueError(f"{model}: unexpected trajectory IDs")

    if any("error" in row for row in latest.values()):
        raise ValueError(f"{model}: unsuccessful trajectories")

    return sorted(latest.values(), key=lambda row: row["instance_id"])


def rescue_rate(step):

    return 1.0 - step["p_fail"]


def get_step(row, index):

    return next(
        step for step in row["per_step"]
        if step["i"] == index
    )


def label_rescue_rate(row):

    return rescue_rate(get_step(row, row["label_step"]))


def evaluate_rule(rows, predict):

    predictions = []

    for row in rows:

        step = predict(row)

        agent = (
            get_step(row, step)["agent"]
            if step is not None
            else None
        )

        error = (
            abs(step - row["label_step"])
            if step is not None
            else None
        )

        predictions.append({
            "instance_id": row["instance_id"],
            "label_step": row["label_step"],
            "predicted_step": step,
            "agent_correct": agent == row["label_agent"],
            "absolute_error": error,
        })

    n = len(predictions)

    covered = [
        p for p in predictions
        if p["predicted_step"] is not None
    ]

    errors = [
        p["absolute_error"]
        for p in covered
    ]

    exact_hits = sum(e == 0 for e in errors)

    return {
        "n": n,
        "n_predictions": len(covered),
        "coverage": len(covered) / n,
        "agent_accuracy": sum(p["agent_correct"] for p in predictions) / n,
        "exact_step_accuracy": exact_hits / n,
        "step_pm1_accuracy": sum(e <= 1 for e in errors) / n,
        "step_pm3_accuracy": sum(e <= 3 for e in errors) / n,
        "selective_exact_accuracy": (exact_hits / len(covered) if covered else None),
        "mae_on_predictions": (mean(errors) if errors else None),
        "predictions": predictions,
    }


def analyze_model(rows, rules):

    label_rates = [
        label_rescue_rate(row)
        for row in rows
    ]

    zero_agent_rescue = sum(
        all(
            rescue_rate(step) == 0
            for step in row["per_step"]
            if not step["env"]
        )
        for row in rows
    )

    diagnostics = {
        "completed": len(rows),
        "factual_sanity_rate": mean(row["factual_still_fails"] for row in rows),
        "mean_label_rescue_rate": mean(label_rates),
        "labels_with_any_rescue": sum(rate > 0 for rate in label_rates),
        "zero_agent_rescue_trajectories": zero_agent_rescue,
        "total_rollouts": sum(row["rollouts"] for row in rows),
        "total_runtime_seconds": sum(row["elapsed_s"] for row in rows),
        "mean_runtime_seconds": mean(row["elapsed_s"] for row in rows),
    }

    evaluations = {
        name: evaluate_rule(rows, predict)
        for name, predict in rules.items()
    }

    evaluations["hybrid"] = evaluate_rule(
        rows,
        lambda row: row["predicted_step"],
    )

    return {
        "diagnostics": diagnostics,
        "rules": evaluations,
    }


def validate_pair(llama, gemma):

    for left, right in zip(llama, gemma):

        for field in [
            "instance_id",
            "label_step",
            "label_agent",
        ]:
            if left[field] != right[field]:
                raise ValueError(
                    f"Paired results disagree on {field}"
                )

        def structure(row):
            return [
                (s["i"], s["agent"], s["env"])
                for s in row["per_step"]
            ]

        if structure(left) != structure(right):
            raise ValueError("Trajectory structure mismatch")


def print_report(model, rows, analysis):

    print(f"\n===== {model.upper()} =====")

    for key, value in analysis["diagnostics"].items():

        if isinstance(value, float):
            value = round(value, 6)

        print(f"{key}: {value}")

    print("\nAttribution rule evaluation:")

    print(
        f"{'rule':12} {'pred':>5} "
        f"{'agent':>8} {'exact':>8} "
        f"{'+/-1':>8} {'+/-3':>8} "
        f"{'sel.ex':>8} {'MAE':>8}"
    )

    for name, result in analysis["rules"].items():

        selective = result["selective_exact_accuracy"]
        mae = result["mae_on_predictions"]

        selective_text = (
            f"{selective:.1%}"
            if selective is not None
            else "N/A"
        )

        mae_text = (
            f"{mae:.2f}"
            if mae is not None
            else "N/A"
        )

        print(
            f"{name:12} "
            f"{result['n_predictions']:5d} "
            f"{result['agent_accuracy']:8.1%} "
            f"{result['exact_step_accuracy']:8.1%} "
            f"{result['step_pm1_accuracy']:8.1%} "
            f"{result['step_pm3_accuracy']:8.1%} "
            f"{selective_text:>8} "
            f"{mae_text:>8}"
        )

    print("\nLabel-step rescue diagnostics:")

    for row in rows:

        step = get_step(row, row["label_step"])

        rescues = round(
            rescue_rate(step) * step["k"]
        )

        print(
            f"{row['instance_id']}: "
            f"label={row['label_step']}, "
            f"rescues={rescues}/{step['k']}, "
            f"rate={rescue_rate(step):.1%}, "
            f"CI={step['ci']}"
        )

    print("\nComplete rescue curves:")

    for row in rows:

        print(f"\n{row['instance_id']}")

        for step in row["per_step"]:

            marker = (
                " <-- LABEL"
                if step["i"] == row["label_step"]
                else ""
            )

            role = "env" if step["env"] else "agent"

            print(
                f"  step={step['i']:2d} "
                f"rescue={rescue_rate(step):6.1%} "
                f"K={step['k']} "
                f"CI={step['ci']} "
                f"{role} {step['agent']}"
                f"{marker}"
            )


def main():

    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--results-dir",
        type=Path,
        default=ROOT / "raw_outputs",
    )

    args = parser.parse_args()

    rules = load_upstream_rules()

    llama = load_results(args.results_dir, "llama")
    gemma = load_results(args.results_dir, "gemma")

    validate_pair(llama, gemma)

    analyses = {}

    for model, rows in [
        ("llama", llama),
        ("gemma", gemma),
    ]:

        analysis = analyze_model(rows, rules)
        analyses[model] = analysis

        print_report(model, rows, analysis)

    print("\n===== PAIRED LABEL-STEP RESCUE RATES =====")

    for left, right in zip(llama, gemma):

        l_rate = label_rescue_rate(left)
        g_rate = label_rescue_rate(right)

        print(
            f"{left['instance_id']}: "
            f"Llama={l_rate:.1%}, "
            f"Gemma={g_rate:.1%}, "
            f"difference={(g_rate-l_rate)*100:+.1f} pp"
        )

    print("\n===== PAIRED RULE PREDICTIONS =====")

    for name in analyses["llama"]["rules"]:

        print(f"\n{name}")

        left = analyses["llama"]["rules"][name]
        right = analyses["gemma"]["rules"][name]

        for l, g in zip(
            left["predictions"],
            right["predictions"],
        ):

            print(
                f"{l['instance_id']}: "
                f"label={l['label_step']}, "
                f"Llama={l['predicted_step']}, "
                f"Gemma={g['predicted_step']}"
            )


if __name__ == "__main__":
    main()
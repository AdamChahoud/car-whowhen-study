import argparse
import hashlib
import importlib.util
import json
import os
import platform
import subprocess
import sys

from pathlib import Path
from unittest.mock import patch
from urllib.request import urlopen

from car.bench.whowhen import load_instance

from download_dataset import load_manifest, verify_file


ROOT = Path(__file__).resolve().parents[1]

UPSTREAM = ROOT / "upstream" / "car"
CONFIG_PATH = ROOT / "configs" / "experiment.json"
MANIFEST_PATH = ROOT / "dataset_manifest.json"

OUTPUT_DIR = ROOT / "raw_outputs"


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_config() -> dict:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def verify_upstream(expected_commit: str) -> None:

    actual_commit = subprocess.check_output(
        ["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"],
        text=True,
    ).strip()

    if actual_commit != expected_commit:
        raise RuntimeError(f"Unexpected upstream commit: {actual_commit}")

    subprocess.run(
        [
            "git", "-C", str(UPSTREAM),
            "diff", "--quiet", "HEAD", "--",
        ],
        check=True,
    )


def load_trajectories() -> list:

    manifest = load_manifest()
    subset = manifest["subset"]

    instances = []

    for entry in manifest["trajectories"]:

        path = verify_file(entry)
        instance = load_instance(path, subset=subset)

        if instance.instance_id != entry["id"]:
            raise ValueError("Unexpected trajectory ID")

        label = instance.mistake_step

        if not 0 <= label < len(instance.history):
            raise ValueError("Invalid annotation index")

        annotated = instance.history[label]

        if annotated.agent != instance.mistake_agent:
            raise ValueError("Annotation alignment failed")

        if annotated.is_env:
            raise ValueError("Annotated step is not an agent")

        instances.append(instance)

    expected_ids = [f"Algorithm-Generated/{i}" for i in range(1, 6)]
    actual_ids = [instance.instance_id for instance in instances]

    if actual_ids != expected_ids:
        raise ValueError(f"Unexpected sample: {actual_ids}")

    return instances


def load_upstream_runner():

    path = UPSTREAM / "scripts" / "whowhen_run.py"
    spec = importlib.util.spec_from_file_location("upstream_whowhen_run", path)

    if spec is None or spec.loader is None:
        raise ImportError("Cannot load upstream runner")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def ollama_get(base_url: str, endpoint: str) -> dict:

    with urlopen(f"{base_url}{endpoint}", timeout=30) as response:
        return json.load(response)


def get_run_metadata(config: dict, model_key: str) -> dict:

    base_url = config["ollama_url"]
    model = config["models"][model_key]

    version = ollama_get(base_url, "/api/version")
    models = ollama_get(base_url, "/api/tags")

    installed = next(
        (
            item for item in models["models"]
            if item["name"] == model["tag"]
        ),
        None,
    )

    if installed is None:
        raise RuntimeError(f"Model not installed: {model['tag']}")

    return {
        "model": model,
        "model_digest": installed["digest"],
        "ollama_version": version["version"],
        "ollama_url": base_url,
        "upstream_commit": config["upstream_commit"],
        "config_sha256": file_hash(CONFIG_PATH),
        "manifest_sha256": file_hash(MANIFEST_PATH),
        "lockfile_sha256": file_hash(UPSTREAM / "uv.lock"),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "parameters": config["parameters"],
    }


def prepare_output(model_key: str, metadata: dict) -> Path:

    directory = OUTPUT_DIR / model_key
    directory.mkdir(parents=True, exist_ok=True)

    results = directory / "results.jsonl"
    metadata_path = directory / "metadata.json"

    if metadata_path.exists():

        existing = json.loads(metadata_path.read_text(encoding="utf-8"))
        if existing != metadata:
            raise RuntimeError(
                "Run metadata has changed. "
                "Refusing to mix experimental runs."
            )

    else:

        if results.exists():
            raise RuntimeError("Existing results have no run metadata.")

        metadata_path.write_text(
            json.dumps(metadata, indent=2) + "\n",
            encoding="utf-8",
        )

    return results


def main() -> None:

    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--model",
        required=True,
        choices=["llama", "gemma"],
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs without running inference.",
    )

    args = parser.parse_args()
    config = load_config()

    verify_upstream(config["upstream_commit"])

    instances = load_trajectories()
    runner = load_upstream_runner()

    model = config["models"][args.model]
    parameters = config["parameters"]

    print("===== CAR EXPERIMENT =====")
    print("Model:", model["name"])
    print("Ollama tag:", model["tag"])
    print("Upstream:", config["upstream_commit"])

    print("\nSelected trajectories:")

    for instance in instances:
        print(
            f"  {instance.instance_id}: "
            f"{len(instance.history)} steps"
        )

    print("\nParameters:")
    print(json.dumps(parameters, indent=2))

    if args.dry_run:
        print("\nDry run successful. No inference executed.")
        return

    # Restrict the upstream client to our local Ollama server.
    os.environ["OPENAI_BASE_URL"] = config["ollama_url"] + "/v1"
    os.environ["OPENAI_API_KEY"] = "ollama"

    metadata = get_run_metadata(config, args.model)
    results = prepare_output(args.model, metadata)

    print("\nModel digest:", metadata["model_digest"])
    print("Results:", results)

    # Replace ONLY the dataset-loading function.
    # Preserve all upstream inference and attribution logic.
    with patch.object(runner, "fetch_subset", return_value=instances):
        runner.main(
            model=model["tag"],
            k_max=parameters["k_max"],
            concurrency=parameters["concurrency"],
            horizon=parameters["horizon"],
            surrogate_max_tokens=parameters["surrogate_max_tokens"],
            per_instance_minutes=parameters["per_instance_minutes"],
            limit=len(instances),
            results=results,
        )

    print("\nExperiment runner finished.")
    print("Inspect result rows for failures or timeouts.")


if __name__ == "__main__":
    main()
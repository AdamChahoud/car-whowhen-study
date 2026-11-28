import argparse
import hashlib
import json

from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "dataset_manifest.json"
DATA_DIR = ROOT / "data"


def sha256(data: bytes) -> str:
    """Return the SHA-256 checksum of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def load_manifest() -> dict:
    """Load the frozen dataset specification."""
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def local_path(entry: dict) -> Path:
    """Resolve the local path of a trajectory."""
    return DATA_DIR / f"{entry['id']}.json"


def verify_file(entry: dict) -> Path:
    """Reject missing files or checksum mismatches."""

    path = local_path(entry)

    if not path.is_file():
        raise FileNotFoundError(f"Missing trajectory: {path}")

    actual = sha256(path.read_bytes())
    expected = entry["sha256"]

    if actual != expected:
        raise ValueError(
            f"Checksum mismatch: {path}\n"
            f"Expected: {expected}\n"
            f"Actual:   {actual}"
        )

    return path


def download_dataset() -> None:
    """Download only the trajectories in the manifest."""

    manifest = load_manifest()

    dataset = manifest["dataset"]
    revision = manifest["revision"]

    print(f"Dataset: {dataset}")
    print(f"Revision: {revision}\n")

    for entry in manifest["trajectories"]:

        path = local_path(entry)

        if path.exists():
            verify_file(entry)
            print(f"[CACHED & VERIFIED] {entry['id']}")
            continue

        remote_path = quote(entry["path"], safe="/")

        url = (
            f"https://huggingface.co/datasets/{dataset}"
            f"/resolve/{revision}/{remote_path}"
        )

        print(f"[DOWNLOADING] {entry['id']}")

        with urlopen(url, timeout=60) as response:
            content = response.read()

        if sha256(content) != entry["sha256"]:
            raise ValueError(f"Downloaded checksum mismatch: {entry['id']}")

        path.parent.mkdir(parents=True, exist_ok=True)

        temporary = path.with_suffix(".json.tmp")
        temporary.write_bytes(content)
        temporary.replace(path)

        verify_file(entry)

        print(f"[VERIFIED] {entry['id']}")

    print("\nAll pinned trajectories are verified.")


def verify_dataset() -> None:
    """Verify local data without accessing the network."""

    manifest = load_manifest()

    for entry in manifest["trajectories"]:
        verify_file(entry)
        print(f"[VERIFIED] {entry['id']}")

    print("\nDataset integrity check passed.")


def main() -> None:

    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify existing files without downloading.",
    )

    args = parser.parse_args()

    if args.verify_only:
        verify_dataset()
    else:
        download_dataset()


if __name__ == "__main__":
    main()
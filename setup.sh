#!/usr/bin/env bash

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

UPSTREAM_URL="https://github.com/jaineet17/causal-agent-replay.git"
UPSTREAM_COMMIT="db90fa28b97164c35e7c524e4597b8cbdb3035af"
UPSTREAM_DIR="$ROOT/upstream/car"

PYTHON_VERSION="3.12.3"

echo "===== CAR REPRODUCTION SETUP ====="

for command in git uv; do
    if ! command -v "$command" >/dev/null 2>&1; then
        echo "Missing required command: $command"
        exit 1
    fi
done

mkdir -p "$ROOT/upstream"

if [ ! -d "$UPSTREAM_DIR/.git" ]; then
    echo "Cloning upstream CAR repository..."

    git clone --no-checkout \
        "$UPSTREAM_URL" "$UPSTREAM_DIR"

    git -C "$UPSTREAM_DIR" checkout \
        --detach "$UPSTREAM_COMMIT"
fi

ACTUAL_COMMIT="$(git -C "$UPSTREAM_DIR" rev-parse HEAD)"

if [ "$ACTUAL_COMMIT" != "$UPSTREAM_COMMIT" ]; then
    echo "ERROR: Unexpected upstream commit."
    echo "Expected: $UPSTREAM_COMMIT"
    echo "Actual:   $ACTUAL_COMMIT"
    exit 1
fi

if ! git -C "$UPSTREAM_DIR" diff --quiet HEAD --; then
    echo "ERROR: Upstream tracked files have been modified."
    exit 1
fi

echo "Verified upstream commit: $ACTUAL_COMMIT"

echo "Installing locked Python dependencies..."

cd "$UPSTREAM_DIR"

uv sync --locked --python "$PYTHON_VERSION"

echo "Verifying Python environment..."

uv run --locked python --version

uv run --locked python -c \
    "import car; print('CAR imported successfully')"

uv run --locked python -c \
    "import numpy, scipy, openai; print('Dependencies OK')"

echo ""
echo "===== SETUP COMPLETE ====="
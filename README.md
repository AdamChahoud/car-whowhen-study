# Causal Agent Replay — Reproduction and Extension

Reproduction of Causal Agent Replay (CAR) using five Who&When benchmark trajectories, comparing Llama 3.2 3B Instruct and Gemma 3 4B Instruct.

## Experimental Configuration

- Upstream CAR version: `0.2.0`
- Upstream commit: `db90fa28b97164c35e7c524e4597b8cbdb3035af`
- Dataset: `Kevin355/Who_and_When`
- Dataset subset: Algorithm-Generated, instances 1–5
- Maximum rollouts per step: 8
- Replay horizon: 5
- Concurrency: 4
- Context length: 8192 tokens
- Python: 3.12.3
- Ollama: 0.40.19

The complete experimental configuration is available 
in [configs/experiment.json](configs/experiment.json).

The experimental design is documented in [PROTOCOL.md](PROTOCOL.md).

## Reproduction Instructions

### 1. Prerequisites

- [uv](https://docs.astral.sh/uv/)
- [Ollama](https://ollama.com/)
- A compatible inference device

The original experiments were executed on a single NVIDIA A40
GPU (48 GB VRAM) using RunPod and Ubuntu 24.04 LTS.

Dataset preparation, synthetic testing, analysis and plotting
can be performed locally without a GPU.

### 2. Clone and Set Up

```bash
git clone https://github.com/AdamChahoud/car-whowhen-study.git
cd car-whowhen-study

chmod +x setup.sh
./setup.sh
```

The setup script retrieves the pinned upstream CAR implementation
and installs its locked Python dependencies.

### 3. Download and Verify the Dataset

```bash
upstream/car/.venv/bin/python scripts/download_dataset.py

upstream/car/.venv/bin/python \
    scripts/download_dataset.py --verify-only
```

The selected trajectories are verified against the dataset revision and SHA-256 
checksums recorded in [dataset_manifest.json](dataset_manifest.json).

### 4. Validate the Pipeline

Run both dry-run configurations:

```bash
upstream/car/.venv/bin/python \
    scripts/run_experiment.py --model llama --dry-run

upstream/car/.venv/bin/python \
    scripts/run_experiment.py --model gemma --dry-run
```

Execute the synthetic integration test:

```bash
upstream/car/.venv/bin/python scripts/test_integration.py
```

These tests do not require model inference.

### 5. Install and Configure Ollama

Using linux, install the version used in the original experiments:

```bash
curl -fsSL https://ollama.com/install.sh \
    | OLLAMA_VERSION=0.40.19 sh
```

For alternative installation methods, consult the
[official Ollama documentation](https://docs.ollama.com/linux).

Ensure that another Ollama server is not already running
before starting the configured instance.

From the repository root:

```bash
mkdir -p logs raw_outputs models

export OLLAMA_HOST=127.0.0.1:11434
export OLLAMA_CONTEXT_LENGTH=8192
export OLLAMA_NUM_PARALLEL=4
export OLLAMA_MAX_LOADED_MODELS=1
export OLLAMA_MODELS="$(pwd)/models"

nohup ollama serve > logs/ollama.log 2>&1 &

echo $! > logs/ollama.pid
```

Once the server has initialized, verify the connection:

```bash
curl --fail http://127.0.0.1:11434/api/version
```

For NVIDIA GPU execution, verify GPU availability:

```bash
nvidia-smi
```

### 6. Download the Models

```bash
ollama pull gemma3:4b-it-q4_K_M

ollama pull llama3.2:3b-instruct-q4_K_M

ollama list
```

### 7. Run Real-Model Smoke Tests

```bash
set -o pipefail

upstream/car/.venv/bin/python -u \
    scripts/smoke_test.py --model gemma

ollama ps

upstream/car/.venv/bin/python -u \
    scripts/smoke_test.py --model llama

ollama ps
```

### 8. Execute the Experiments

Run the models sequentially.

Gemma extension:

```bash
upstream/car/.venv/bin/python -u \
    scripts/run_experiment.py --model gemma \
    2>&1 | tee logs/gemma_run.log
```

Llama baseline:

```bash
upstream/car/.venv/bin/python -u \
    scripts/run_experiment.py --model llama \
    2>&1 | tee logs/llama_run.log
```

Each model took approximately eleven minutes to evaluate
on an NVIDIA A40.

Experimental outputs are stored in:

```text
raw_outputs/
├── gemma/
│   ├── metadata.json
│   └── results.jsonl
└── llama/
    ├── metadata.json
    └── results.jsonl
```


### 9. Evaluate the Results

Execute the original CAR reporting implementation:

```bash
upstream/car/.venv/bin/python \
    upstream/car/scripts/whowhen_report.py \
    --results raw_outputs/llama/results.jsonl

upstream/car/.venv/bin/python \
    upstream/car/scripts/whowhen_report.py \
    --results raw_outputs/gemma/results.jsonl
```

Run the comparative analysis:

```bash
mkdir -p logs

upstream/car/.venv/bin/python \
    scripts/analyze_results.py \
    | tee logs/analysis_summary.txt
```

### 10. Generate Figures

```bash
cd upstream/car

uv run --locked \
    --with matplotlib==3.10.8 \
    python ../../scripts/plot_results.py
```

Generated figures and numerical summaries are stored in:

```text
logs/figures/
```

Analysis and visualization require no additional inference.

## Experimental Results

| Metric | Llama 3.2 3B | Gemma 3 4B |
|---|---:|---:|
| Completed trajectories | 5/5 | 5/5 |
| Mean annotated-step rescue | 5.0% | 5.0% |
| Argmax agent accuracy | 20% | 20% |
| Argmax exact-step accuracy | 20% | 0% |
| Cliff agent accuracy | 20% | 40% |
| Cliff exact-step accuracy | 20% | 20% |
| CI-gated coverage | 0% | 20% |
| Factual-failure sanity | 100% | 100% |
| Total rollouts | 304 | 300 |
| Runtime | 642.6 s | 654.1 s |

Replacing Llama with Gemma did not improve mean annotated-step
rescue on the evaluated sample. Attribution performance varied
across prediction rules.

## Reproducibility Note

The upstream implementation, Python dependencies, dataset
revision and experimental configuration are pinned.

Model digests and execution metadata are recorded in the
generated metadata files. Exact artifact reproduction also
requires matching the original model digests.

Due to stochastic LLM generation, repeated experiments may
produce different numerical results.

The findings are descriptive and limited to the five selected
trajectories. The study reproduces CAR's Who&When benchmark
procedure rather than the complete original paper.

## Report and Results

The research report explains the original methodology, reproduction procedure and findings, interpretation and limitations.

- [Research report](docs/report.pdf)
- [Detailed experimental metrics](results/metrics.json)
- [Attribution-rule comparison](results/rule_metrics.csv)
- [Execution revision](results/STUDY_COMMIT.txt)
- [Llama execution metadata](results/llama_metadata.json)
- [Gemma execution metadata](results/gemma_metadata.json)

## References

- [Causal Agent Replay — Original Paper](https://arxiv.org/abs/2606.08275v1)
- [Original CAR Repository](https://github.com/jaineet17/causal-agent-replay)
- [CAR Who&When Benchmark Notes](https://github.com/jaineet17/causal-agent-replay/blob/db90fa28b97164c35e7c524e4597b8cbdb3035af/RESEARCH/phase_6_benchmark.md)
- [Who&When Paper](https://arxiv.org/abs/2505.00212)
- [Who&When Dataset](https://huggingface.co/datasets/Kevin355/Who_and_When)

## Author

Adam Chahoud  
KTH Royal Institute of Technology  
2026
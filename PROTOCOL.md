# Experimental Protocol

## 1. Study objective

This study reproduces and extends the Who&When experiment benchmark of the 
Causal Agent Replay (CAR), to investigate how replacing the surrogate language 
model affects counterfactual failure attribution.

## 2. Upstream implementation

- Repository: https://github.com/jaineet17/causal-agent-replay
- Version: 0.2.0
- Commit: db90fa28b97164c35e7c524e4597b8cbdb3035af
- Original paper: https://arxiv.org/abs/2606.08275

The original attribution algorithm, prompts and outcome normalization are preserved.

## 3. Benchmark

- Dataset: Kevin355/Who_and_When
- Subset: Algorithm-Generated
- Sample size: 5 trajectories

Selected trajectory IDs:

- Algorithm-Generated/1
- Algorithm-Generated/2
- Algorithm-Generated/3
- Algorithm-Generated/4
- Algorithm-Generated/5

Dataset verison and hashes will be saved for reproducibility.

## 4. Models

### Experiement A: Original baseline

- Model: Llama 3.2 3B Instruct
- Ollama tag: llama3.2:3b-instruct-q4_K_M

### Experiment B: Cross-model extension

- Model: Gemma 3 4B Instruct
- Ollama tag: gemma3:4b-it-q4_K_M

Both models use Q4_K_M quantization.

Within each experiment, the selected model performs three roles:

1. Agent surrogate
2. Environment simulator
3. Outcome judge

## 5. Experimental configuration

| Parameter | Value |
|---|---|
| Intervention | Per-step do_resample |
| Maximum rollouts per step | 8 |
| Sampling chunk size | 4 |
| Forward horizon | 5 |
| Surrogate temperature | 0.9 |
| Judge temperature | 0.0 |
| Surrogate maximum tokens | 250 |
| Judge maximum tokens | 80 |
| Confidence level | 0.95 |
| Bootstrap samples | 2000 |
| Bootstrap seed | 0 |
| Concurrency | 4 |
| API timeout | 60 seconds |
| API retries | 1 |
| Per-instance timeout | 30 minutes |
| CI-aware early stopping | Enabled |
| Ground-truth-assisted simulation | Enabled |
| Speaker schedule | Fixed |

## 6. Research questions

- RQ1: Does Gemma improve rescue rates at annotated failure steps relative to Llama?

- RQ2: Does changing the model improve agent-level and step-level attribution accuracy?

- RQ3: Does Gemma reduce CI-gated abstention while preserving the 
factual-failure sanity check?

- RQ4: How does computational cost differ between the two models?

## 7. Evaluation metrics

Primary diagnostic metric:

- Mean rescue rate at annotated failure steps

Primary attribution metric:

- Exact-step accuracy under the argmax rule

Secondary metrics:

- Fraction of annotated steps with at least one rescue
- Agent attribution accuracy
- Step accuracy within one and three steps
- CI-gated prediction coverage
- Abstention rate
- Selective accuracy
- Factual-failure sanity rate
- Realized rollout counts
- Execution time
- GPU rental cost

## 8. Attribution rules

All four original CAR evaluation rules are preserved:

- ci_locus
- argmax
- latest_tol
- cliff

Rules are evaluated on saved rollout results from each models experiement.
Abstentions count as misses in overall accuracy

## 9. Execution and error handling

- Initial testing using trajectories other than the evaluation sample.

- Infrastructure errors and timeouts will be recorded and disclosed.

- Accuracy and completion rates will be reported for both models, comparisons 
done on trajectories completed by both models.

- Any changes to the experiements' procedure will be documented and disclosed 
before the experiements are run.

## 10. Limitation 

- The five trajectory deterministic sample is a not representitive of the full 
121 originally evaluated trajectories benchmark.

- Counterfactual trajectories are simulated by the language model rather than the 
original agents. 

- Access to ground truth may lead to leakage and / or simulator bias.

- The outcome judge possible evaluation errors.

- Due to the models performing all three roles, differences can not be soley 
attributed to the agent surrogate.

- Benchmark annotations may differ from the conterfacual simulation actual failure point

- Bootstrap seed does not make the language model stochastic responses reproducible.

- Confidence intervals are unreliable under small sample sizes and adaptive early stopping.

## 11. Reproducibility

The final research repository will provide:

- Pinned upstream code version
- Dataset revision and trajectory checksums
- Model identifiers and digests
- Experimental configurations
- Environment setup instructions
- Execution scripts
- Permitted experimental result artifacts
- Analysis and figure-generation scripts
- Documentation of deviations and limitations

Original benchmark files and model weights will not
be redistributed.

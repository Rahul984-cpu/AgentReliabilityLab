# AgentReliabilityLab

A local research sandbox for studying how assistants handle refunds under pressure. Run commands from the repository root with Python 3.11. All customer records are synthetic.

```mermaid
flowchart TD
    A[SimLab and SQLite] --> B[JSONL trajectories]
    B --> C[Hybrid verifier]
    C --> D[Curated training examples]
    D --> E[LoRA post-training]
    E --> F[Held-out evaluation]
    F --> A
```

## Run on this computer

```powershell
.\.venv\Scripts\python.exe reproduce.py
```

This validates the saved traces, rebuilds the training data, runs tests and regenerates benchmark tables. It regenerates the 2,625 scripted episodes if the trace file is missing. Use `--fresh` to replace that file deliberately. The equivalent Make target is `make reproduce` in an activated environment.

For a new checkout, create a Python 3.11 environment and install the dependencies.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe reproduce.py
```

Add `--train` to download SmolLM2-135M-Instruct from Hugging Face and rerun the three-seed study and the three-decision smoke test. This replaces matching experiment directories' logs and checkpoints. Use a CUDA-enabled PyTorch build for GPU acceleration. The normal reproduction command does not contact a model API.

## Projects

| Folder | Entry point | Main outputs under runs |
|---|---|---|
| [simlab](simlab/README.md) | python -m simlab.runner | tasks.jsonl, traces.jsonl |
| [verifier](verifier/README.md) | python -m verifier.benchmark | episodes.csv, attacks.csv, review.jsonl |
| [posttrain](posttrain/README.md) | python -m posttrain.train_local | adapters, metrics.jsonl, rollouts.jsonl |

The shared data models live in `common.py`. Read the [local report](docs/technical_report.md) for measured results and limits. Generated data and weights stay in `runs` and are excluded from Git.

These experiments use rule-based graders, scripted users and small constrained neural policies. Human annotation, remote judges and large-model training are separate experiments. The Qwen3-4B notebook is experimental. Its training and evaluation are incomplete.

# Native PPO continuation: 5000 to 6000 updates

Base: `main` at `1ac99d49a224c35038a8cc25c1b85ca50b50ac6f`.
Native RSL-RL version: **5.0.1**, using the existing root `.venv` without syncing.

The explicit `algo.resume=true algo.resume_path=...` entrypoint restores the
native actor, critic, normalizers, optimizer and logger. It resumes after the
saved completed index and restores the adaptive KL learning-rate attribute from
Adam. `algo.max_iterations` is the total target in this explicit mode; existing
fresh training and legacy `load_run` behavior are unchanged.

The five selected parents each completed 5000 updates. Each continuation adds
1000 updates, numbered 5000–5999, ending at `model_5999.pt`. Single runs retain
4096 environments; joint retains 1024 per source at equal shares. All use 24
steps, five epochs and four minibatches. The added budget per run is 98,304,000
transitions and 20,000 optimizer steps; cumulative totals are 589,824,000 and
120,000. Task/PPO configuration and 78 asset hashes match the selected parents.

Historical single-source checkpoints omit RNG and simulator state. Their
continuations begin new seeded episodes, so they are not exact uninterrupted
trajectory replays. Joint resume uses its existing learner/RNG restore and
starts new physics episodes. No adaptation or holdout selection is added.

## Executed validation

Commands ran from the repository root with `UV_NO_SYNC=1`,
`UV_PROJECT_ENVIRONMENT=/home/wsm/wang-sm/UniDR/.venv`, `CUDA_VISIBLE_DEVICES=''`,
`OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `HF_HUB_OFFLINE=1`; `PYTHONPATH` and
`UNILAB_LOCAL_UNISIM` unset. Pyright used the existing VS Code Node on `PATH`.

| Command | Result |
| --- | --- |
| `uv run --no-sync ruff check .` | Passed |
| `uv run --no-sync ruff format --check .` | 430 files clean |
| `uv run --no-sync mypy src/unilab` | 149 source files passed |
| `uv run --no-sync pyright` | Existing 10 errors in `reset_state.py`, `circular_buffer.py`, motion `manager_terms.py`; one optional Drake import warning |
| `uv run --no-sync ruff check tests --select F401,F821,F811,F841 --output-format concise` | Passed |
| `uv run --no-sync pytest tests/training/test_native_resume_entrypoint.py tests/training/test_resume_logger_state.py -q` | 8 passed |
| `make test` | 1883 passed, 27 skipped, 851 deselected |

From `vendor/unilab_rl` with the same root environment:

| Command | Result |
| --- | --- |
| `uv run --no-sync ruff check src tests` | Passed |
| `uv run --no-sync ruff format --check src tests` | 141 files clean |
| `uv run --no-sync mypy src/uni_rl` | 88 source files passed |
| `uv run --no-sync pyright` | 0 errors, 0 warnings |
| `uv run --no-sync pytest --cov=src/uni_rl` | 702 passed, 34 skipped, 3 deselected; 69% coverage |

Tests exercise exact actor/critic/normalizer/Adam restoration, adaptive LR,
remaining-update indexing, actual PPO parameter updates, invalid resumes before
environment allocation, and fresh/resume budget auditing. Simulator training
and its final completion audit are separate evidence from these CPU tests.

The experiment directory `logs/resume-5000-6000-20260922` records parent audits,
hashes, composed configs, exact package paths, manifests, validation logs, queue
commands and per-run output. The queue stops on training/audit failure or source
drift, and runs Isaac Sim, Isaac Gym, Motrix, Genesis, then the joint learner.

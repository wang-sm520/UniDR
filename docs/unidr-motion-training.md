# Fixed four-source G1 motion tracking

This task uses Isaac Sim, Isaac Gym, Genesis and Motrix as four environment
services feeding one shared feedforward PPO learner. Each source contributes
1024 environments and 24 control steps per iteration: 4096 environments,
98304 transitions, five full epochs and 20 optimizer steps. Source shares remain
25%; neither source scheduling nor periodic probe/reset is enabled.

The base is `g1_motion_tracking/mujoco`, not the flip task or Motrix's separate
reward variant. All sources use the same 29-joint dance asset, observation groups
(actor160/critic286), action scale0.25, rewards, termination thresholds,
50Hz control and 150Hz physics. The 870-frame clip is
`motions/g1/dance1_subject2_part.npz`, SHA256
`b530b9f4301d2499d619cdb22efd37cd26aa2aacef4b866c16a45f510ff83355`.
The asset hub downloads it on first use; meshes/motions are not committed.

Compared with the canonical task, this experiment explicitly enables empirical
normalization, disables robot self-collision for all four sources, makes the
critic observation group explicit, and sets the requested training budget.
The native adaptive **reference-frame** sampler and initial pose/velocity/joint
perturbations remain enabled. They are separate from simulator allocation.
The 10-second episode limit remains; native reference-end behavior is unchanged.
True termination takes priority over timeout; only pure timeouts bootstrap from
the final observation. Policies and normalizer statistics are shared centrally.

## Train

Use the installed isolated vendor SDKs and this checkout's UniLab/runtime/UniSim
imports. On the current server:

```bash
source /home/wsm/wang-sm/UniDR/.codex/activate.sh /home/wsm/wang-sm/UniDR-motion-four-source
export PYTHONPATH="$PWD/src:$PWD/vendor/unilab_rl/src:$PWD/vendor/unisim/src"
export UNILAB_LOCAL_UNISIM="$PWD/vendor/unisim"
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
uv run --no-sync python scripts/train_unidr.py \
  task=g1_motion_tracking/unidr_single_gpu \
  algo.num_envs=1024 algo.max_iterations=10000 \
  training.log_dir=/absolute/new/motion-run/train
```

`algo.num_envs` is per source. Initialization is fresh by default. The run uses
learner seed1 and source seeds2/3/4/5. Outputs include the composed config,
asset/source manifest, TensorBoard events, `synchronous_metrics.jsonl` and
complete-iteration checkpoints every500 iterations. The final checkpoint is
`model_9999.pt`; exact target totals are983040000 transitions and200000 optimizer
steps. Logs number iterations from zero.

For four devices select `task=g1_motion_tracking/unidr_four_gpu` and expose
`CUDA_VISIBLE_DEVICES=0,1,2,3`: Isaac Sim/Gym/Genesis physics use0/1/2, Motrix
physics usesCPU, and the sole inference/PPO learner usesGPU3. This mapping has
configuration tests; four-GPU physical execution has not been verified here.

For a small physical smoke use `algo.num_envs=2 algo.max_iterations=2` and a fresh
output directory. Capacity validation uses1024 environments per source and100
iterations. Formal training must start fresh in another directory afterward.
Use a persistent service with `KillMode=control-group` for long runs so nested
vendor workers are reclaimed on errors. Do not blindly retry stateful steps.

## Audit and resume

```bash
uv run --no-sync python vendor/unilab_rl/examples/report_synchronous.py \
  /absolute/new/motion-run/train /absolute/new/motion-run/report \
  --expected-iterations 10000 --num-envs 1024
```

The audit checks all source budgets, complete epochs, optimizer and normalizer
counts, final checkpoint state and parameter changes. Learning curves do not
establish task success. MuJoCo is a held-out evaluation source and does not
participate in this training or checkpoint selection. The existing flip-specific
video/success scripts must not be used to score this dance without a task-specific
evaluation protocol.

Resume uses the same owner and a fresh output directory with `algo.resume=true`
and `algo.resume_path=/absolute/path/model_N.pt`. `algo.max_iterations` is the
desired total number of updates. The learner/optimizer/normalizer/RNG restore at
a completed boundary; all physical pools reset into new episodes. It does not
restore exact simulator state.

Focused tests: `uv run python -m pytest tests/training/test_synchronous_motion.py`.
Opt-in native checks set `UNIDR_MOTION_REAL_BACKEND` to one of the four sources
and use `-m slow -k real_motion_source`; they check fixed reference frames with
reset perturbations disabled **only in that diagnostic**, then step real physics.
This extension reuses [the central PPO ADR](../vendor/unilab_rl/docs/adr/0002-central-synchronous-ppo.md).

# Fixed four-source G1 motion tracking

User authorization (2026-10-10): expose a fixed-ratio G1MotionTracking training
task, then train from scratch for 10000 iterations with 4096 total environments.
Base: UniDR main 520765c7ee4691f7b0a16c5824ae64633487c59a. Work is isolated on
codex/g1-motion-four-source-20261010; no publication or changes to historical runs.

This uses existing central inference, source-local GAE and one shared PPO learner
under vendor/unilab_rl/docs/adr/0002-central-synchronous-ppo.md. UniLab owns the
new task configurations, registry entries and task-specific asset checks. No
runtime lifecycle or IPC change is needed. MuJoCo supplies the canonical task
configuration but is not a training source or checkpoint selector.

The four owners inherit g1_motion_tracking/mujoco: dance1_subject2_part.npz,
29 DoF, 50 Hz control, 150 Hz physics, native rewards/terminations/action scale,
adaptive reference-phase sampling and native initial-state perturbations.
Reference-phase sampling is not adaptive simulator allocation. Explicit experiment
overrides are empirical normalization, disabled self-collision in all sources,
1024 environments per source and a total of 10000 updates. The critic group is
explicit. Four sources each contribute 24 steps (25%); no periodic probe/reset.
Every update uses 98304 transitions and 5 epochs x 4 minibatches. Target budget:
983040000 transitions, 200000 optimizer steps, final model_9999.pt.

Acceptance: task equality and rejection tests, existing flip regression checks,
real backend reference/reset smoke, four sources x2 environments x2 updates,
four sources x1024 environments x100 updates capacity verification, repository
checks, and a fresh persistent 10000-update run with checkpoint/budget auditing.
Four-GPU mapping is covered by configuration tests; this host has one RTX3090.
Code/config/tests/docs remain one bounded child (<=15 files, <=800 net lines).

Audit: UniLab/unilab_rl/UniSim licenses are Apache-2.0. UniDR pins runtime1.2.0,
RSL-RL5.0.1; runtime's own uv.lock uses5.5.0. Validation uses the existing actual
5.0.1 environment, Torch2.8.0+cu128, Genesis1.3.3, Motrix0.8.2. No dependency
installation is authorized or needed. Record commands, results and source hashes
under this checkout's ignored logs before starting the production run.

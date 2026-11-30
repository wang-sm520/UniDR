from pathlib import Path

from hydra import compose, initialize_config_dir


def test_isaacsim_mimic_dance_preserves_flip_training_contract():
    conf = Path(__file__).resolve().parents[2] / "src/unilab/conf/ppo"
    with initialize_config_dir(config_dir=str(conf), version_base="1.3"):
        flip = compose("config", ["task=g1_flip_tracking/isaacsim_mimic_x2"])
        dance = compose("config", ["task=g1_motion_tracking_deploy/isaacsim_mimic_x2"])

    # The dance has 870 samples at 50 Hz. Starting from frame zero, the
    # historical 10 s timeout would reset every environment before its tail.
    flip.training.task_name = "G1MotionTrackingDeploy"
    flip.env.commands.motion.params.motion_file = "motions/g1/dance1_subject2_part.npz"
    flip.env.max_episode_seconds = 870 / 50
    assert dance.env.ctrl_dt == 0.02
    assert dance == flip
    for group in ("actor", "critic"):
        assert list(dance.env.observations[group].terms) == list(flip.env.observations[group].terms)

"""Invalid explicit resumes fail before allocating simulator resources."""

import pytest
from omegaconf import OmegaConf

from unilab.scripts import train_rsl_rl


@pytest.mark.parametrize(
    "resume,path,load_run,error",
    [
        (True, None, "-1", ValueError),
        (False, "unused.pt", "-1", ValueError),
        (True, "unused.pt", "previous-run", ValueError),
        (True, "missing.pt", "-1", FileNotFoundError),
    ],
)
def test_invalid_resume_fails_before_device_or_environment_setup(
    tmp_path, monkeypatch, resume, path, load_run, error
):
    def unexpected_setup(*args, **kwargs):
        pytest.fail("invalid resume reached resource setup")

    monkeypatch.setattr(train_rsl_rl, "resolve_dp_topology", unexpected_setup)
    cfg = OmegaConf.create(
        {
            "training": {"play_only": False},
            "algo": {
                "resume": resume,
                "resume_path": str(tmp_path / path) if path else None,
                "load_run": load_run,
            },
        }
    )
    with pytest.raises(error):
        train_rsl_rl.main.__wrapped__(cfg)

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

DEPLOY = Path(__file__).resolve().parents[1]
REPO = DEPLOY.parent
sys.path.insert(0, str(DEPLOY))

DEFAULT_BUNDLE = Path(
    "/home/wsm/wang-sm/UniDR-motion-deploy-dr/logs/motion-deploy-dr-20261015/formal/bundle"
)
DEFAULT_GOLDEN = REPO / "logs/real-deploy-20261031/golden/golden_mujoco_nominal.npz"
G1_XML = REPO / "src/unilab/assets/robots/g1/g1.xml"


def _path(env: str, default: Path) -> Path:
    path = Path(os.environ.get(env, default))
    if not path.exists():
        pytest.skip(f"{env} not available: {path}")
    return path


@pytest.fixture(scope="session")
def bundle_dir() -> Path:
    return _path("UNIDR_DEPLOY_BUNDLE", DEFAULT_BUNDLE)


@pytest.fixture(scope="session")
def bundle(bundle_dir):
    from unidr_g1_deploy.bundle import load_bundle

    return load_bundle(bundle_dir)


@pytest.fixture(scope="session")
def golden_path() -> Path:
    return _path("UNIDR_DEPLOY_GOLDEN", DEFAULT_GOLDEN)


@pytest.fixture(scope="session")
def g1_xml() -> Path:
    return _path("UNIDR_G1_XML", G1_XML)


def _cases() -> list[tuple[str, Path, Path]]:
    """Parity cases: the 154-D formal dance, plus ``UNIDR_DEPLOY_CASES=bundle=golden,...``."""
    cases = [("formal-154", DEFAULT_BUNDLE, DEFAULT_GOLDEN)]
    for item in filter(None, os.environ.get("UNIDR_DEPLOY_CASES", "").split(",")):
        bundle, golden = item.split("=")
        cases.append((Path(bundle).name, Path(bundle), Path(golden)))
    return cases


def pytest_generate_tests(metafunc):
    if "case" in metafunc.fixturenames:
        cases = _cases()
        metafunc.parametrize("case", cases, ids=[c[0] for c in cases], indirect=True)


@pytest.fixture(scope="session")
def case(request):
    import numpy as np
    from unidr_g1_deploy.bundle import load_bundle

    _, bundle, golden = request.param
    if not bundle.exists() or not golden.exists():
        pytest.skip(f"parity case not available: {bundle} / {golden}")
    with np.load(golden) as data:
        return load_bundle(bundle), {k: data[k] for k in data.files}

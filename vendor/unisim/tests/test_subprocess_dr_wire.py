"""DR commands must cross NumPy 2 host / NumPy 1 vendor worker boundaries."""

import pickle
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from unisim.backend.isaacgym.backend import IsaacGymBackend
from unisim.backend.subprocess_ipc import protocol
from unisim.dr.types import (
    INTERVAL_TERM_BODY_LINEAR_VELOCITY_DELTA,
    IntervalTermOp,
    ResetRandomizationPayload,
)


def backend():
    instance = IsaacGymBackend.__new__(IsaacGymBackend)
    instance._require_state = Mock()
    instance._require_materialized = Mock(return_value=SimpleNamespace(num_dof=1))
    instance._num_envs, instance._base_body_id = 2, 0
    instance._slots = {
        name: np.zeros(shape, dtype=protocol.slot_dtype(name))
        for name, shape in protocol.slot_shapes(2, 1, 2).items()
    }
    instance._dr_metadata = {
        "supported_reset_terms": ["body_mass"],
        "supports_velocity_delta": True,
    }
    instance._dr_defaults = {"body_mass": np.ones((2, 2))}
    instance._request = Mock(return_value={})
    # No process was started; avoid the destructor's normal worker lifecycle.
    instance._closed = True
    return instance


def test_reset_wire_contains_no_numpy_pickle_globals():
    instance = backend()
    instance.set_state(
        np.array([1]),
        np.zeros((1, 8)),
        np.zeros((1, 7)),
        ResetRandomizationPayload(body_mass=np.array([[2.0, 3.0]])),
    )
    command, payload = instance._request.call_args.args
    assert command == protocol.CMD_SET_STATE
    assert payload == {"count": 1, "randomization": {"body_mass": [[2.0, 3.0]]}}
    assert b"numpy" not in pickle.dumps(payload, protocol=4)


def test_velocity_wire_omits_unselected_rows_and_numpy_globals():
    instance = backend()
    # UniLab's Entity still binds the legacy bool; both declarations agree.
    assert instance.get_dr_capabilities().supports_interval_body_velocity_delta
    instance._apply_root_velocity_delta(
        IntervalTermOp(
            INTERVAL_TERM_BODY_LINEAR_VELOCITY_DELTA,
            np.array([[[0.0, 0.0, 0.0]], [[1.0, 2.0, 3.0]]]),
            body_ids=np.array([0]),
        )
    )
    command, payload = instance._request.call_args.args
    assert command == protocol.CMD_VELOCITY_DELTA
    assert payload == {"env_ids": [1], "delta": [[1.0, 2.0, 3.0]]}
    assert b"numpy" not in pickle.dumps(payload, protocol=4)

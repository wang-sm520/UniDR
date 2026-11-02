"""Observe actual backend controls to pin physical-substep delay and filtering."""

import numpy as np
import pytest

from tests.envs.test_flip_mimic import make_mimic_env


@pytest.mark.parametrize("delay", [1, 2, 3])
@pytest.mark.parametrize("alpha", [0.8, 1.0])
def test_mimic_delivers_each_physics_substep(monkeypatch, delay, alpha):
    env = make_mimic_env()
    try:
        env.reset(seed=7)
        action = env.action_manager.get_term("joint_pos")
        action.delay.fill(delay)
        action.alpha.fill(alpha)
        backend_step = env._backend.step
        delivered = []

        def step(ctrl, nsteps):
            delivered.append((ctrl.copy(), nsteps))
            return backend_step(ctrl, nsteps)

        monkeypatch.setattr(env._backend, "step", step)
        previous, filtered = np.zeros((2, 29)), np.zeros((2, 29))
        expected = []
        for value in (0.2, 0.4):
            raw = np.full((2, 29), value, dtype=np.float32)
            controls = env.apply_action(raw, env.state)
            assert controls.shape == (2, 4, 29)
            for substep in range(4):
                delayed = previous if substep < delay else raw
                filtered += alpha * (delayed - filtered)
                expected.append(filtered * action.scale + action.offset)
            env._step_physics(controls)
            previous = raw
            np.testing.assert_array_equal(env.action_manager.action, raw)
        assert not env._uses_pre_step_control
        assert len(delivered) == 8
        for (actual, nsteps), target in zip(delivered, expected, strict=True):
            assert nsteps == 1
            np.testing.assert_allclose(actual, target, atol=1e-7)

        untouched = action.applied_action[1].copy()
        alpha_before, delay_before = action.alpha[1].copy(), action.delay[1].copy()
        action.reset(np.array([0]))
        np.testing.assert_array_equal(action.applied_action[0], 0)
        np.testing.assert_array_equal(action.applied_action[1], untouched)
        np.testing.assert_array_equal(action.alpha[1], alpha_before)
        np.testing.assert_array_equal(action.delay[1], delay_before)

        action.delay.fill(0)
        action.alpha.fill(1)
        raw = np.full((2, 29), 100, dtype=np.float32)
        env.apply_action(raw, env.state)
        np.testing.assert_allclose(action.target, raw * action.scale + action.offset, atol=1e-6)
        assert np.any(action.target > action._entity.data.soft_joint_pos_limits[:, 1])
    finally:
        env.close()

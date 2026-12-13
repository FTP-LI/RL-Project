"""Give roll progress credit for motion during actual floor load."""

import torch
import warp as wp
from mjlab_microduck.tasks import mdp

from getup_support_credit_device import SolvedFloorLoad


class SolvedRollProgress:
    name = 'roulade_progress'

    def __init__(self, env, load_fraction, *, enabled):
        self.env = env
        self.enabled = enabled
        manager = env.reward_manager
        self.term = manager.get_term_cfg(self.name)
        self.original_reward = self.term.func
        assert (env.physics_dt, env.step_dt, env.cfg.decimation) == (.004, .02, 5)
        assert env.cfg.auto_reset and manager._scale_by_dt
        assert self.original_reward is mdp.roulade_progress and self.term.weight == 8.
        assert self.term.params == dict(target_angle=2. * torch.pi, max_paid_rate=5.)
        # The floor reducer is shared with the get-up learner. Roll progress
        # uses the total normal load channel rather than foot transfer credit.
        self.solved = SolvedFloorLoad(env, single_foot_minimum=load_fraction, both_feet_minimum=load_fraction)
        self.loads = wp.to_torch(self.solved.normal)
        self.force_threshold = load_fraction * self.solved.weight
        self.before = torch.empty_like(env.sim.data.qpos[:, 3:7])
        spawn = env._roulade_accum
        self.geometric, self.supported, self.frontier = (spawn.clone() for _ in range(3))
        self.readback = None
        self.samples = 0
        self.torch_stream = torch.cuda.current_stream(env.device)
        self.read_stream = wp.stream_from_torch(self.torch_stream)
        self.original_step, self.original_physics = env.step, env.sim.step
        self.term.func = self.rate
        env.step, env.sim.step = self.step, self.physics

    def physics(self):
        assert torch.cuda.current_stream(self.env.device) == self.torch_stream
        quaternion = self.env.sim.data.qpos[:, 3:7]
        with wp.ScopedStream(self.read_stream, sync_enter=True, sync_exit=True):
            self.before.copy_(quaternion)
        self.original_physics()
        # Pair the integrated pose interval with the contact forces from the
        # collision solve of that interval, before the control-boundary forward.
        with wp.ScopedStream(self.read_stream, sync_enter=True, sync_exit=True):
            self.solved.capture()
            step = mdp.wrap_to_pi(mdp._roulade_pitch_angle(quaternion) - mdp._roulade_pitch_angle(self.before))
            flat = ((.866 - mdp._lateral_axis_z(quaternion).abs()) / (.866 - .5)).clamp(0., 1.)
            loaded = self.loads[:, 0] > self.force_threshold
            supported = torch.where(step < 0., step, step * flat.square() * (3. - 2. * flat) * loaded)
            self.geometric.add_(step)
            self.supported.add_(supported)
            if self.readback is not None:
                self.readback(self.before, quaternion, self.loads, step, supported)
        self.samples += 1

    def rate(self, env, *, target_angle, max_paid_rate):
        assert self.samples == env.cfg.decimation
        # Keep the original accumulators and latch for the remaining rewards
        # and scoring. Only this term's payment may use the solved-load clock.
        original = self.original_reward(env, target_angle=target_angle, max_paid_rate=max_paid_rate)
        updated = torch.maximum(self.frontier, torch.minimum(self.geometric, self.supported))
        delta = (updated.clamp(max=target_angle) - self.frontier.clamp(max=target_angle))
        self.frontier.copy_(updated)
        self.stock_rate = original
        self.solved_rate = delta.clamp(0., max_paid_rate * env.step_dt) / (env.step_dt * target_angle)
        return self.solved_rate if self.enabled else self.stock_rate

    def step(self, action):
        self.samples = 0
        result = self.original_step(action)
        assert self.samples == self.env.cfg.decimation
        reset = result[2] | result[3]
        # RewardManager has already stored the terminal payment. Reset only
        # the ended worlds to their new spawn frontier for the next action.
        spawn = self.env._roulade_accum
        for value in (self.frontier, self.geometric, self.supported):
            value.copy_(torch.where(reset, spawn, value))
        return result

    def check(self):
        self.solved.check()
        assert bool(torch.isfinite(self.frontier).all()), 'Nonfinite solved roll progress'

    def close(self):
        self.env.step, self.env.sim.step = self.original_step, self.original_physics
        self.term.func = self.original_reward

"""Read solver contacts after each physics step, without advancing the simulation."""
import csv
import numpy as np
import mujoco
import warp as wp
from mujoco_warp._src.support import contact_force


class SolverRecorder:
    def __init__(self, env, output):
        self.env = env
        self.output = output
        model = env.sim.mj_model
        self.floor = np.flatnonzero(model.geom_type == mujoco.mjtGeom.mjGEOM_PLANE)
        assert len(self.floor) == 1
        self.feet = [model.geom(f'robot/{side}_foot_collision').id for side in ('left', 'right')]
        data = env.sim.wp_data
        capacity = data.contact.geom.shape[0]
        self.ids = wp.array(np.arange(capacity, dtype=np.int32), device=data.contact.geom.device)
        self.forces = wp.zeros(capacity, dtype=wp.spatial_vector, device=self.ids.device)
        self.rows = []
        self.enabled = False
        self.original = env.metrics_manager.compute_substep
        env.metrics_manager.compute_substep = self.record

    def control_step(self, condition, step):
        self.enabled = condition == 'forward' and 48 <= step <= 78
        self.step = step
        self.substep = 0

    def record(self):
        self.original()
        if not self.enabled:
            return
        self.substep += 1
        data = self.env.sim.wp_data
        contact_force(self.env.sim.wp_model, data, self.ids, True, self.forces)
        count = int(data.nacon.numpy()[0])
        geom = data.contact.geom.numpy()[:count]
        world = data.contact.worldid.numpy()[:count]
        distance = data.contact.dist.numpy()[:count]
        vertical = self.forces.numpy()[:count, 2]
        dt = self.env.physics_dt
        t = (self.step - 1) * self.env.step_dt + self.substep * dt
        for e in range(self.env.num_envs):
            for side, foot in zip(('left', 'right'), self.feet):
                on_second = (geom[:, 1] == foot) & (geom[:, 0] == self.floor[0])
                on_first = (geom[:, 0] == foot) & (geom[:, 1] == self.floor[0])
                keep = (on_second | on_first) & (world == e)
                force = np.where(on_second, vertical, -vertical)[keep].sum()
                self.rows.append((self.step, self.substep, round(1000*t, 6), e, side,
                                  int(keep.sum()), int((distance[keep] <= 0).sum()), float(force)))

    def finish(self):
        self.env.metrics_manager.compute_substep = self.original
        assert len(self.rows) == 31 * self.env.cfg.decimation * self.env.num_envs * 2
        with (self.output / 'forward-substeps.csv').open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(('step', 'substep', 'solve_end_ms', 'env', 'foot', 'pairs', 'penetrating', 'vertical_N'))
            writer.writerows(self.rows)

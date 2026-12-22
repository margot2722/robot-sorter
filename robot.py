"""The arm: go to a point, open or close the fingers."""
import mujoco
import numpy as np

DOWN = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1.0]])   # the hand points at the floor, fingers left and right
TIP = 0.1034                           # distance from the hand to the fingertips, in metres


class Robot:
    def __init__(self, model, data, on_step=None):
        self.model, self.data = model, data
        self.on_step = on_step         # called after each control step (used to film)
        self.ghost = mujoco.MjData(model)   # a copy, to compute joint angles without moving the real arm
        self.hand = model.body("hand").id
        self.q = data.ctrl[:7].copy()  # the joint angles we are asking for
        self.goal = self.tip()

    def tip(self):
        """Where the point between the fingertips is now."""
        return self.data.xpos[self.hand] + self.data.xmat[self.hand].reshape(3, 3) @ [0, 0, TIP]

    def joints_for(self, point, rounds=60):
        """Inverse kinematics: find the joint angles that put the fingertips at `point`, hand down.

        We start from the current angles, look at the error, and take small steps that reduce it.
        """
        g, m = self.ghost, self.model
        g.qpos[:] = self.data.qpos
        g.qpos[:7] = self.q
        jac_pos, jac_rot = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        for _ in range(rounds):
            mujoco.mj_kinematics(m, g)
            mujoco.mj_comPos(m, g)
            rot = g.xmat[self.hand].reshape(3, 3)
            tip = g.xpos[self.hand] + rot @ [0, 0, TIP]
            turn = 0.5 * sum(np.cross(rot[:, i], DOWN[:, i]) for i in range(3))
            error = np.concatenate([point - tip, turn])
            if np.linalg.norm(error) < 1e-4:
                break
            mujoco.mj_jac(m, g, jac_pos, jac_rot, tip, self.hand)
            J = np.vstack([jac_pos[:, :7], jac_rot[:, :7]])
            step = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(6), error)
            g.qpos[:7] = np.clip(g.qpos[:7] + np.clip(step, -0.2, 0.2),
                                 m.jnt_range[:7, 0], m.jnt_range[:7, 1])
        return g.qpos[:7].copy()

    def wait(self, seconds):
        for _ in range(int(seconds / 0.02)):
            self.data.ctrl[:7] = self.q
            for _ in range(int(0.02 / self.model.opt.timestep)):
                mujoco.mj_step(self.model, self.data)
            if self.on_step:
                self.on_step()

    def move_to(self, point, speed=0.4):
        """Go to `point` in a straight line, at `speed` metres per second."""
        point = np.asarray(point, float)
        start, n = self.goal.copy(), max(1, int(np.linalg.norm(point - self.goal) / speed / 0.02))
        for i in range(1, n + 1):
            self.q = self.joints_for(start + (point - start) * i / n)
            self.wait(0.02)
        self.goal = point
        self.wait(0.3)
        # Gravity pulls the arm a few millimetres too low. Measure the miss and aim that much further.
        self.q = self.joints_for(point + (point - self.tip()))
        self.wait(0.2)

    def turn_to_work(self, angle=0.0):
        """Turn the base so the arm faces the cubes."""
        for a in np.linspace(self.q[0], angle, 75):
            self.q[0] = a
            self.wait(0.02)
        self.wait(0.3)
        self.goal = self.tip()

    def fingers(self, open_):
        self.data.ctrl[7] = 255 if open_ else 0
        self.wait(0.5)

    def holding(self):
        """True if something keeps the closed fingers apart."""
        return self.data.qpos[7] + self.data.qpos[8] > 0.02

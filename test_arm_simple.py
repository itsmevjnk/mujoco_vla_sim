import time
import numpy as np
import mujoco
from mujoco import viewer

import os
XML_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "franka_sim", "franka_panda.xml")

EE_SITE_NAME = "end_effector"
CUBE_BODY_NAME = "cube_object"

# Actuators
ARM_ACTUATORS = list(range(7))
R_GRIPPER_ACT = 7
L_GRIPPER_ACT = 8

# Franka gripper limits
GRIPPER_OPEN = 0.04
GRIPPER_CLOSED = 0.0

CONTROL_HZ = 50
STEP_SCALE = 0.3
DAMPING = 1e-4


def ik_step(model, data, site_id, target_pos, target_quat):
    """
    Cartesian IK with position + orientation control
    """

    # --- position error ---
    ee_pos = data.site_xpos[site_id].copy()
    pos_err = target_pos - ee_pos
    dpos = STEP_SCALE * pos_err

    # --- orientation error ---
    site_xmat = data.site_xmat[site_id].copy()  # shape (9,)
    current_quat = np.zeros(4)
    mujoco.mju_mat2Quat(current_quat, site_xmat)


    quat_err = target_quat - current_quat
    drot = 0.2 * quat_err[:3]  # small orientation correction

    # --- Jacobian ---
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    mujoco.mj_jacSite(model, data, jacp, jacr, site_id)

    J = np.vstack([jacp, jacr])
    dx = np.hstack([dpos, drot])

    dq = J.T @ np.linalg.solve(J @ J.T + DAMPING * np.eye(6), dx)

    for i in ARM_ACTUATORS:
        q_des = data.qpos[i] + dq[i]
        low, high = model.actuator_ctrlrange[i]
        data.ctrl[i] = np.clip(q_des, low, high)


def main():
    model = mujoco.MjModel.from_xml_path(XML_PATH)
    data = mujoco.MjData(model)

    ee_site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, EE_SITE_NAME)
    cube_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, CUBE_BODY_NAME)

    assert ee_site >= 0, "end_effector site not found"
    assert cube_body >= 0, "cube_object not found"

    # Neutral grasp orientation (gripper level, pointing down)
    TARGET_QUAT = np.array([1.0, 0.0, 0.0, 0.0])

    print("Running deterministic grasp test...")

    with viewer.launch_passive(model, data) as v:
        phase = 0
        timer = 0

        while v.is_running():
            cube_pos = data.xpos[cube_body].copy()

            # ---------------- PHASE 0: approach above cube ----------------
            if phase == 0:
                target = cube_pos + np.array([0.0, 0.0, 0.15])
                ik_step(model, data, ee_site, target, TARGET_QUAT)

                data.ctrl[R_GRIPPER_ACT] = GRIPPER_OPEN
                data.ctrl[L_GRIPPER_ACT] = GRIPPER_OPEN

                if np.linalg.norm(data.site_xpos[ee_site] - target) < 0.01:
                    phase = 1
                    print("✓ Above cube")

            # ---------------- PHASE 1: descend to grasp height ----------------
            elif phase == 1:
                # Cube center is at z = 0.03; top is at 0.06
                target = cube_pos + np.array([0.0, 0.0, 0.06])
                ik_step(model, data, ee_site, target, TARGET_QUAT)

                if np.linalg.norm(data.site_xpos[ee_site] - target) < 0.008:
                    phase = 2
                    timer = 0
                    print("✓ At grasp height")

            # ---------------- PHASE 2: close gripper ----------------
            elif phase == 2:
                data.ctrl[R_GRIPPER_ACT] = GRIPPER_CLOSED
                data.ctrl[L_GRIPPER_ACT] = GRIPPER_CLOSED

                timer += 1
                if timer > 40:
                    phase = 3
                    print("✓ Gripper closed")

            # ---------------- PHASE 3: lift ----------------
            elif phase == 3:
                target = cube_pos + np.array([0.0, 0.0, 0.25])
                ik_step(model, data, ee_site, target, TARGET_QUAT)

            mujoco.mj_step(model, data)
            v.sync()
            time.sleep(1.0 / CONTROL_HZ)


if __name__ == "__main__":
    main()

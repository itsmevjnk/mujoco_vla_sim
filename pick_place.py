import time
import numpy as np
import mujoco
from mujoco import viewer

# ================= CONFIG =================
XML_PATH = "franka_sim/scene_2.xml"

EE_SITE = "end_effector"
CUBE_BODY = "cube_object"
BOTTLE_BODY = "bottle_object"
CUBE_WELD = "cube_grasp"

CONTROL_HZ = 50

# Gripper actuators (position)
GRIPPER_OPEN = 0.04
GRIPPER_CLOSED = 0.0
R_GRIPPER_ACT = 7
L_GRIPPER_ACT = 8

# Neutral upright pose (object-agnostic)
HOME_QPOS = np.array([0.0, -0.6, 0.0, -1.6, 0.0, 1.2, 0.0], dtype=np.float64)

# Target offsets (tuned for Panda)
DESCEND_HEIGHT = 0.12
GRASP_HEIGHT = 0.035
LIFT_HEIGHT = 0.25

PLACE_OFFSET = np.array([0.0, -0.12, 0.10])
ABOVE_PLACE_Z = 0.18

# Grasp gating (CRITICAL)
WELD_DIST_THRESH = 0.028   # only weld if EE is really near cube
GRASP_HOLD_TICKS = 12      # keep gripper closed a bit before lifting


# ================= IK SERVO =================
def servo_to_target(model, data, ee_site_id, target_pos):
    """Distance-scaled velocity IK servo toward target_pos"""
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    mujoco.mj_jacSite(model, data, jacp, jacr, ee_site_id)

    ee_pos = data.site_xpos[ee_site_id].copy()
    err = target_pos - ee_pos
    dist = float(np.linalg.norm(err))

    gain = float(np.clip(3.0 * dist, 0.2, 1.5))
    dx = np.hstack([gain * err, np.zeros(3)])
    J = np.vstack([jacp, jacr])

    dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), dx)
    data.ctrl[:7] = dq[:7]


# ================= WELD HELPERS =================
def set_weld(model, data, eq_id, active: bool):
    """
    Robustly toggle equality constraint across MuJoCo python bindings.

    Some builds expose eq_active0 on model, some on data.
    We'll try both.
    """
    val = 1 if active else 0
    if hasattr(model, "eq_active0") and model.eq_active0.size > 0:
        model.eq_active0[eq_id] = val
        return
    if hasattr(data, "eq_active") and data.eq_active.size > 0:
        data.eq_active[eq_id] = val
        return
    raise AttributeError("Could not find eq_active0 on model or eq_active on data. Check MuJoCo version/bindings.")


def ee_close_to_cube(data, ee_site_id, cube_body_id, thresh=WELD_DIST_THRESH):
    ee_pos = data.site_xpos[ee_site_id]
    cube_pos = data.xpos[cube_body_id]
    return float(np.linalg.norm(ee_pos - cube_pos)) < float(thresh)


# ================= MAIN =================
def main():
    model = mujoco.MjModel.from_xml_path(XML_PATH)
    data = mujoco.MjData(model)

    ee_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, EE_SITE)
    cube_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, CUBE_BODY)
    bottle_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, BOTTLE_BODY)
    cube_weld_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, CUBE_WELD)

    assert ee_site_id >= 0, f"EE site not found: {EE_SITE}"
    assert cube_id >= 0, f"Cube body not found: {CUBE_BODY}"
    assert bottle_id >= 0, f"Bottle body not found: {BOTTLE_BODY}"
    assert cube_weld_id >= 0, f"Cube weld not found: {CUBE_WELD}"

    # ---------- RESET ----------
    data.qpos[:7] = HOME_QPOS
    data.qvel[:] = 0.0
    data.qpos[7:9] = GRIPPER_OPEN
    mujoco.mj_forward(model, data)

    # Disable weld on reset
    set_weld(model, data, cube_weld_id, False)

    phase = 0
    timer = 0
    welded = False

    print("Running deterministic pick-and-place with CONTACT-GATED WELD")
    print(f"Using weld '{CUBE_WELD}' (id={cube_weld_id}), thresh={WELD_DIST_THRESH:.3f}m")

    with viewer.launch_passive(model, data) as v:
        while v.is_running():
            cube_pos = data.xpos[cube_id].copy()
            bottle_pos = data.xpos[bottle_id].copy()
            ee_pos = data.site_xpos[ee_site_id].copy()

            above_cube = cube_pos + np.array([0.0, 0.0, DESCEND_HEIGHT])
            grasp_pos = cube_pos + np.array([0.0, 0.0, GRASP_HEIGHT])
            lift_pos = cube_pos + np.array([0.0, 0.0, LIFT_HEIGHT])

            above_place = bottle_pos + np.array([0.0, 0.0, ABOVE_PLACE_Z])
            place_pos = bottle_pos + PLACE_OFFSET

            # ========== FSM ==========
            if phase == 0:  # move above cube
                servo_to_target(model, data, ee_site_id, above_cube)
                open_gripper = True
                if np.linalg.norm(ee_pos - above_cube) < 0.015:
                    phase = 1

            elif phase == 1:  # descend
                servo_to_target(model, data, ee_site_id, grasp_pos)
                open_gripper = True
                if np.linalg.norm(ee_pos - grasp_pos) < 0.007:
                    phase = 2
                    timer = 0
                    welded = False
                    set_weld(model, data, cube_weld_id, False)

            elif phase == 2:  # close, WAIT UNTIL CLOSE ENOUGH, then weld
                open_gripper = False

                # Keep servoing to grasp point while closing (prevents "stopping short")
                servo_to_target(model, data, ee_site_id, grasp_pos)

                if (not welded) and ee_close_to_cube(data, ee_site_id, cube_id):
                    set_weld(model, data, cube_weld_id, True)
                    welded = True
                    timer = 0  # start hold timer after weld
                    print("🔩 WELD ON (contact gated)")

                # Only proceed after weld is on and we held a bit
                if welded:
                    timer += 1
                    if timer >= GRASP_HOLD_TICKS:
                        phase = 3

            elif phase == 3:  # lift
                servo_to_target(model, data, ee_site_id, lift_pos)
                open_gripper = False
                if np.linalg.norm(ee_pos - lift_pos) < 0.02:
                    phase = 4

            elif phase == 4:  # move above bottle
                servo_to_target(model, data, ee_site_id, above_place)
                open_gripper = False
                if np.linalg.norm(ee_pos - above_place) < 0.02:
                    phase = 5

            elif phase == 5:  # descend to place
                servo_to_target(model, data, ee_site_id, place_pos)
                open_gripper = False
                if np.linalg.norm(ee_pos - place_pos) < 0.012:
                    phase = 6
                    timer = 0

            elif phase == 6:  # release
                open_gripper = True
                if welded:
                    set_weld(model, data, cube_weld_id, False)
                    welded = False
                    print("🧲 WELD OFF (release)")

                timer += 1
                if timer > 20:
                    print("✅ Pick-and-place complete.")
                    break

            # ---------- GRIPPER ----------
            finger = GRIPPER_OPEN if open_gripper else GRIPPER_CLOSED
            data.ctrl[R_GRIPPER_ACT] = finger
            data.ctrl[L_GRIPPER_ACT] = finger

            mujoco.mj_step(model, data)
            v.sync()
            time.sleep(1.0 / CONTROL_HZ)


if __name__ == "__main__":
    main()

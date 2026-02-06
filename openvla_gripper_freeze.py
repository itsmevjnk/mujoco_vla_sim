import time
import numpy as np
import mujoco
from mujoco import viewer
from PIL import Image

import torch
from transformers import AutoModelForVision2Seq, AutoProcessor


# ---------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------
import os
XML_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "franka_sim", "scene.xml")
MODEL_ID = "openvla/openvla-7b"

EE_SITE_NAME = "end_effector"

RENDER_W, RENDER_H = 640, 480
STEP_SCALE = 0.015
CONTROL_HZ = 10
MAX_STEPS = 2000

# Gripper
GRIPPER_OPEN = 0.04
GRIPPER_CLOSED = 0.0
R_GRIPPER_ACT = 7
L_GRIPPER_ACT = 8

# Arrival detection (pose-based, windowed)
POSE_EPS = 1e-4
POSE_STILL_STEPS = 5
MOVE_EPS = 5e-4


# ---------------------------------------------------------------------
def make_prompt(instruction: str) -> str:
    return f"In: What action should the robot take to {instruction}?\nOut:"


def copy_viewer_cam(src: mujoco.MjvCamera, dst: mujoco.MjvCamera):
    dst.type = mujoco.mjtCamera.mjCAMERA_FREE
    dst.lookat[:] = src.lookat
    dst.distance = src.distance
    dst.azimuth = src.azimuth
    dst.elevation = src.elevation


def apply_openvla_arm_action(model, data, action, ee_site_name, step_scale):
    """
    Velocity-actuated arm control via damped least-squares IK
    """
    dpos = step_scale * np.asarray(action[:3], dtype=np.float64)
    drot = step_scale * np.asarray(action[3:6], dtype=np.float64)

    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, ee_site_name)
    if site_id < 0:
        raise RuntimeError(f"End-effector site '{ee_site_name}' not found")

    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    mujoco.mj_jacSite(model, data, jacp, jacr, site_id)

    J = np.vstack([jacp, jacr])
    dx = np.hstack([dpos, drot])

    damping = 1e-4
    dq = J.T @ np.linalg.solve(J @ J.T + damping * np.eye(6), dx)

    # Velocity actuators → ctrl = velocity
    data.ctrl[:7] = dq[:7]

    return float(np.linalg.norm(dpos))


# ---------------------------------------------------------------------
def main():
    # ------------------ MuJoCo ------------------
    model = mujoco.MjModel.from_xml_path(XML_PATH)
    data = mujoco.MjData(model)

    ee_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, EE_SITE_NAME)
    if ee_site_id < 0:
        raise RuntimeError(f"End-effector site '{EE_SITE_NAME}' not found")

    # ------------------ RESET TO DEFAULT STATE (OPTION 1) ------------------
    HOME_QPOS = np.array(
        [
            0.0,        # panda0_joint1 (centered)
        -0.785,      # panda0_joint2 (~ -45°, common neutral)
            0.0,        # panda0_joint3
        -2.356,      # panda0_joint4 (~ -135°, mid of [-pi, 0])
            0.0,        # panda0_joint5
            1.571,      # panda0_joint6 (~ +90°, well inside range)
            0.785,      # panda0_joint7 (~ +45°)
        ],
        dtype=np.float64,
    )

    # HOME_QPOS = np.array(
    #     [
    #         0.0,     # joint1: base straight
    #     -0.6,     # joint2: shoulder slightly forward
    #         0.0,     # joint3
    #     -1.6,     # joint4: much less folded (more upright)
    #         0.0,     # joint5
    #         1.0,     # joint6: wrist up, not over-bent
    #         0.0,     # joint7: neutral wrist roll
    #     ],
    #     dtype=np.float64,
    # )


    data.qpos[:7] = HOME_QPOS
    data.qvel[:7] = 0.0

    data.qpos[7] = GRIPPER_OPEN
    data.qpos[8] = GRIPPER_OPEN
    data.qvel[7:9] = 0.0

    mujoco.mj_forward(model, data)
    # ---------------------------------------------------------------------

    renderer = mujoco.Renderer(model, height=RENDER_H, width=RENDER_W)
    render_cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(render_cam)

    # ------------------ OpenVLA ------------------
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_dtype = torch.bfloat16 if device == "cuda" else torch.float32

    processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
    vla = AutoModelForVision2Seq.from_pretrained(
        MODEL_ID,
        torch_dtype=model_dtype,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    ).to(device)
    vla.eval()

    prompt = make_prompt("Grasp the red cube")

    print("\n--- INSTRUCTIONS ---")
    print("• Move the free camera in the viewer")
    print("• Press ENTER in terminal when ready")
    print("--------------------\n")

    # ------------------ Viewer loop ------------------
    with viewer.launch_passive(model, data) as viewer_ctx:
        input(">>> Press ENTER to start OpenVLA control <<<\n")

        last_control_time = time.time()
        step = 0

        gripper_closed = False
        has_moved = False
        prev_ee_pos = None
        pose_still_counter = 0

        while viewer_ctx.is_running() and step < MAX_STEPS:
            now = time.time()
            if now - last_control_time >= 1.0 / CONTROL_HZ:
                last_control_time = now

                curr_ee_pos = data.site_xpos[ee_site_id].copy()

                if prev_ee_pos is not None:
                    pose_delta = np.linalg.norm(curr_ee_pos - prev_ee_pos)
                    if pose_delta > MOVE_EPS:
                        has_moved = True
                    if has_moved:
                        pose_still_counter = (
                            pose_still_counter + 1
                            if pose_delta < POSE_EPS
                            else 0
                        )

                prev_ee_pos = curr_ee_pos

                copy_viewer_cam(viewer_ctx.cam, render_cam)
                renderer.update_scene(data, camera=render_cam)
                pil_img = Image.fromarray(renderer.render())

                inputs = processor(prompt, pil_img, return_tensors="pt")
                for k, t in inputs.items():
                    inputs[k] = (
                        t.to(device, dtype=model_dtype)
                        if torch.is_floating_point(t)
                        else t.to(device)
                    )

                with torch.no_grad():
                    action = vla.predict_action(
                        **inputs,
                        unnorm_key="nyu_franka_play_dataset_converted_externally_to_rlds",
                        do_sample=False,
                    )

                action = np.asarray(action, dtype=np.float32).reshape(-1)
                ee_speed = apply_openvla_arm_action(
                    model, data, action, EE_SITE_NAME, STEP_SCALE
                )

                if not gripper_closed and has_moved and pose_still_counter >= POSE_STILL_STEPS:
                    gripper_closed = True
                    print(f"🔥 GRIPPER CLOSED at step {step}")

                finger_pos = GRIPPER_CLOSED if gripper_closed else GRIPPER_OPEN
                data.ctrl[R_GRIPPER_ACT] = finger_pos
                data.ctrl[L_GRIPPER_ACT] = finger_pos

                if step % 20 == 0:
                    print(
                        f"[{step:04d}] "
                        f"ee_speed={ee_speed:.4f} "
                        f"pose_still={pose_still_counter} "
                        f"has_moved={has_moved} "
                        f"closed={gripper_closed}"
                    )

                step += 1

            mujoco.mj_step(model, data)
            viewer_ctx.sync()

    print("Simulation finished.")


if __name__ == "__main__":
    main()

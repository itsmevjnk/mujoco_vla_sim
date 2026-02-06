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

# Franka gripper (from gripper_actuator0.xml)
GRIPPER_OPEN = 0.04
GRIPPER_CLOSED = 0.0
R_GRIPPER_ACT = 7
L_GRIPPER_ACT = 8


# ---------------------------------------------------------------------
def make_prompt(instruction: str) -> str:
    return f"In: What action should the robot take to {instruction}?\nOut:"


def copy_viewer_cam(src: mujoco.MjvCamera, dst: mujoco.MjvCamera):
    dst.type = mujoco.mjtCamera.mjCAMERA_FREE
    dst.lookat[:] = src.lookat
    dst.distance = src.distance
    dst.azimuth = src.azimuth
    dst.elevation = src.elevation


def apply_openvla_action(model, data, action, ee_site_name, step_scale):
    """
    action = [dx, dy, dz, dRx, dRy, dRz, gripper]
    """

    # ---------------- Arm IK ----------------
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

    for i in range(7):  # arm actuators ONLY
        q_des = data.qpos[i] + dq[i]
        low, high = model.actuator_ctrlrange[i]
        data.ctrl[i] = np.clip(q_des, low, high)

    # ---------------- Gripper ----------------
    grip = float(np.clip(action[6], 0.0, 1.0))
    finger_pos = GRIPPER_OPEN * (1.0 - grip)

    data.ctrl[R_GRIPPER_ACT] = finger_pos
    data.ctrl[L_GRIPPER_ACT] = finger_pos

    return grip, finger_pos


# ---------------------------------------------------------------------
def main():
    # ------------------ MuJoCo ------------------
    model = mujoco.MjModel.from_xml_path(XML_PATH)
    data = mujoco.MjData(model)
    mujoco.mj_step(model, data)

    renderer = mujoco.Renderer(model, height=RENDER_H, width=RENDER_W)
    render_cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(render_cam)

    # ------------------ OpenVLA ------------------
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
    vla = AutoModelForVision2Seq.from_pretrained(
        MODEL_ID,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    ).to(device)
    vla.eval()

    prompt = make_prompt("Move the gripper to the red cube, open it and when arrived, close the gripper")

    print("\n--- INSTRUCTIONS ---")
    print("• Move the free camera in the viewer")
    print("• Press ENTER in terminal when ready")
    print("--------------------\n")

    # ------------------ Viewer loop ------------------
    with viewer.launch_passive(model, data) as v:
        input(">>> Press ENTER to start OpenVLA control <<<\n")

        last_control_time = time.time()
        step = 0

        while v.is_running() and step < MAX_STEPS:
            now = time.time()
            if now - last_control_time >= 1.0 / CONTROL_HZ:
                last_control_time = now

                # ---------------- CAMERA (FREE VIEWER CAM) ----------------
                copy_viewer_cam(v.cam, render_cam)
                renderer.update_scene(data, camera=render_cam)
                rgb = renderer.render()

                # Keep your existing 90° rotation logic untouched
                pil_img = Image.fromarray(rgb).transpose(Image.ROTATE_90)
                # ----------------------------------------------------------

                inputs = processor(prompt, pil_img).to(device, dtype=dtype)
                with torch.no_grad():
                    action = vla.predict_action(
                        **inputs,
                        unnorm_key="nyu_franka_play_dataset_converted_externally_to_rlds",
                        do_sample=False,
                    )

                action = np.asarray(action, dtype=np.float32).reshape(-1)

                grip, finger_pos = apply_openvla_action(
                    model,
                    data,
                    action,
                    EE_SITE_NAME,
                    STEP_SCALE,
                )

                if step % 20 == 0:
                    print(
                        f"[{step:04d}] "
                        f"dxyz=({action[0]:+.3f},{action[1]:+.3f},{action[2]:+.3f}) "
                        f"grip={grip:.3f} finger={finger_pos:.4f}"
                    )

                step += 1

            mujoco.mj_step(model, data)
            v.sync()

    print("Simulation finished.")


if __name__ == "__main__":
    main()

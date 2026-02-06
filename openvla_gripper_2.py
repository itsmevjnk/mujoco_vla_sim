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
XML_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "franka_sim", "franka_panda.xml")
MODEL_ID = "openvla/openvla-7b"

CAMERA_NAME = "third_person"
EE_SITE_NAME = "end_effector"

RENDER_W, RENDER_H = 640, 480
STEP_SCALE = 0.015
CONTROL_HZ = 10
MAX_STEPS = 2000

# Franka gripper
GRIPPER_OPEN = 0.04
GRIPPER_CLOSED = 0.0
R_GRIPPER_ACT = 7
L_GRIPPER_ACT = 8
ARM_ACTUATORS = list(range(7))


# ---------------------------------------------------------------------
def make_prompt(instruction: str) -> str:
    return f"In: What action should the robot take to {instruction}?\nOut:"


def render_rgb(model, data, camera_name):
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
    if cam_id < 0:
        raise RuntimeError(f"Camera '{camera_name}' not found")

    renderer = mujoco.Renderer(model, height=RENDER_H, width=RENDER_W)
    renderer.update_scene(data, camera=cam_id)
    return renderer.render()


def apply_openvla_action(model, data, q_target, action, ee_site_name):
    """
    action = [dx, dy, dz, dRx, dRy, dRz, gripper]
    """

    # ---------------- Arm IK ----------------
    dpos = STEP_SCALE * np.asarray(action[:3], dtype=np.float64)
    drot = STEP_SCALE * np.asarray(action[3:6], dtype=np.float64)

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

    # ✅ PERSISTENT joint targets (THIS IS THE FIX)
    for i in ARM_ACTUATORS:
        q_target[i] += dq[i]
        low, high = model.actuator_ctrlrange[i]
        q_target[i] = np.clip(q_target[i], low, high)
        data.ctrl[i] = q_target[i]

    # ---------------- Gripper ----------------
    g = float(np.clip(action[6], -1.0, 1.0))
    finger_pos = GRIPPER_CLOSED + (g + 1.0) * 0.5 * (GRIPPER_OPEN - GRIPPER_CLOSED)

    data.ctrl[R_GRIPPER_ACT] = finger_pos
    data.ctrl[L_GRIPPER_ACT] = finger_pos

    return g, finger_pos


# ---------------------------------------------------------------------
def main():
    model = mujoco.MjModel.from_xml_path(XML_PATH)
    data = mujoco.MjData(model)

    print("\n=== Actuators ===")
    for i in range(model.nu):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
        print(f"  {i}: {name}")
    print("=================\n")

    mujoco.mj_step(model, data)

    # ✅ Persistent joint targets initialized ONCE
    q_target = data.qpos[:7].copy()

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

    prompt = make_prompt(
        "move the gripper (end effector) to the red cube, open the gripper and grab it"
    )

    print("Launching MuJoCo viewer...")
    print("Close the window to stop.")

    # ------------------ Viewer loop ------------------
    with viewer.launch_passive(model, data) as v:
        last_control_time = time.time()
        step = 0

        while v.is_running() and step < MAX_STEPS:
            now = time.time()
            if now - last_control_time >= 1.0 / CONTROL_HZ:
                last_control_time = now

                rgb = render_rgb(model, data, CAMERA_NAME)
                pil_img = Image.fromarray(rgb)

                inputs = processor(prompt, pil_img).to(device, dtype=dtype)
                with torch.no_grad():
                    action = vla.predict_action(
                        **inputs,
                        unnorm_key="bridge_orig",
                        do_sample=False,
                    )

                action = np.asarray(action, dtype=np.float32).reshape(-1)

                g, finger_pos = apply_openvla_action(
                    model,
                    data,
                    q_target,
                    action,
                    EE_SITE_NAME,
                )

                if step % 20 == 0:
                    print(
                        f"[{step:04d}] "
                        f"dxyz=({action[0]:+.3f},{action[1]:+.3f},{action[2]:+.3f}) "
                        f"grip={g:+.3f} finger={finger_pos:.4f}"
                    )

                step += 1

            mujoco.mj_step(model, data)
            v.sync()

    print("Simulation finished.")


if __name__ == "__main__":
    main()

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
CONTROL_HZ = 10
MAX_STEPS = 2000

# OpenVLA delta scaling
POS_SCALE = 0.02
ROT_SCALE = 0.05

# Gripper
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


# ---------------------------------------------------------------------
def solve_ik_to_target(model, data, ee_site_id, target_pos, target_rot):
    """
    Damped least-squares IK toward a target EE pose
    """
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    mujoco.mj_jacSite(model, data, jacp, jacr, ee_site_id)

    curr_pos = data.site_xpos[ee_site_id].copy()
    curr_rot = data.site_xmat[ee_site_id].reshape(3, 3)

    pos_err = target_pos - curr_pos
    rot_err = 0.5 * (
        np.cross(curr_rot[:, 0], target_rot[:, 0]) +
        np.cross(curr_rot[:, 1], target_rot[:, 1]) +
        np.cross(curr_rot[:, 2], target_rot[:, 2])
    )

    J = np.vstack([jacp, jacr])
    dx = np.hstack([pos_err, rot_err])

    damping = 1e-3
    dq = J.T @ np.linalg.solve(J @ J.T + damping * np.eye(6), dx)

    data.ctrl[:7] = dq[:7]


# ---------------------------------------------------------------------
def main():
    # ------------------ MuJoCo ------------------
    model = mujoco.MjModel.from_xml_path(XML_PATH)
    data = mujoco.MjData(model)

    ee_site_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_SITE, EE_SITE_NAME
    )
    if ee_site_id < 0:
        raise RuntimeError("EE site not found")

    # Home pose (upright)
    HOME_QPOS = np.array(
        [0.0, -0.6, 0.0, -1.6, 0.0, 1.2, 0.0], dtype=np.float64
    )

    data.qpos[:7] = HOME_QPOS
    data.qvel[:] = 0.0
    data.qpos[7:9] = GRIPPER_OPEN

    mujoco.mj_forward(model, data)

    # Initial EE target
    ee_target_pos = data.site_xpos[ee_site_id].copy()
    ee_target_rot = data.site_xmat[ee_site_id].reshape(3, 3).copy()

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
    ).to(device).eval()

    prompt = make_prompt("Grasp the red cube")

    print("\nPress ENTER to start OpenVLA control\n")

    # ------------------ Viewer loop ------------------
    with viewer.launch_passive(model, data) as v:
        input(">>> ENTER <<<")

        last = time.time()
        step = 0

        while v.is_running() and step < MAX_STEPS:
            now = time.time()
            if now - last >= 1.0 / CONTROL_HZ:
                last = now

                # Camera
                copy_viewer_cam(v.cam, render_cam)
                renderer.update_scene(data, camera=render_cam)
                pil_img = Image.fromarray(renderer.render())

                # OpenVLA inference
                inputs = processor(prompt, pil_img, return_tensors="pt")
                for k, t in inputs.items():
                    inputs[k] = (
                        t.to(device, dtype=dtype)
                        if torch.is_floating_point(t)
                        else t.to(device)
                    )

                with torch.no_grad():
                    action = vla.predict_action(
                        **inputs,
                        unnorm_key="iamlab_cmu_pickup_insert_converted_externally_to_rlds",
                        do_sample=False,
                    )

                action = np.asarray(action, dtype=np.float32).reshape(-1)
                print("action:", np.round(action, 4))

                # ------------------ TARGET INTEGRATION ------------------
                ee_target_pos += POS_SCALE * action[:3]

                # small-angle rotation update
                axis = action[3:6]
                angle = np.linalg.norm(axis)
                if angle > 1e-6:
                    axis /= angle
                    K = np.array([
                        [0, -axis[2], axis[1]],
                        [axis[2], 0, -axis[0]],
                        [-axis[1], axis[0], 0],
                    ])
                    R = (
                        np.eye(3)
                        + np.sin(ROT_SCALE * angle) * K
                        + (1 - np.cos(ROT_SCALE * angle)) * (K @ K)
                    )
                    ee_target_rot = R @ ee_target_rot

                # ------------------ IK TRACKING ------------------
                solve_ik_to_target(
                    model, data, ee_site_id, ee_target_pos, ee_target_rot
                )

                # ------------------ GRIPPER ------------------
                grip_cmd = action[6]
                finger = GRIPPER_CLOSED if grip_cmd > 0 else GRIPPER_OPEN
                data.ctrl[R_GRIPPER_ACT] = finger
                data.ctrl[L_GRIPPER_ACT] = finger

                step += 1

            mujoco.mj_step(model, data)
            v.sync()

    print("Done.")


if __name__ == "__main__":
    main()

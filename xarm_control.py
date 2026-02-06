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
XML_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ufactory_xarm7", "scene.xml")
MODEL_ID = "openvla/openvla-7b"

RENDER_W, RENDER_H = 640, 480
FPS = 5

# PROMPT = (
#     "Move the robotic arm to interact with the red cube.\n\n"
#     "The objective is to position the gripper around the cube and achieve a stable grasp.\n"
#     "Approach the cube from a suitable direction and align the gripper with the cube’s center.\n"
#     "Open the gripper sufficiently before contact, then close gently to secure the cube.\n\n"
# )

PROMPT = "Move the arm to the red cube and grasp it using the gripper"




# Control scaling (VERY important)
JOINT_SCALE = 0.25
GRIPPER_SCALE = 120.0


def make_prompt(instr: str) -> str:
    return f"In: What action should the robot take to {instr}?\nOut:"


def copy_viewer_cam(src: mujoco.MjvCamera, dst: mujoco.MjvCamera):
    dst.type = mujoco.mjtCamera.mjCAMERA_FREE
    dst.lookat[:] = src.lookat
    dst.distance = src.distance
    dst.azimuth = src.azimuth
    dst.elevation = src.elevation


def main():
    model = mujoco.MjModel.from_xml_path(XML_PATH)
    data = mujoco.MjData(model)
    mujoco.mj_step(model, data)

    assert model.nu == 8, f"Expected 8 actuators, got {model.nu}"

    renderer = mujoco.Renderer(model, height=RENDER_H, width=RENDER_W)

    render_cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(render_cam)

    # ---- OpenVLA ----
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32

    processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
    vla = AutoModelForVision2Seq.from_pretrained(
        MODEL_ID,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    ).to(device)
    vla.eval()

    prompt = make_prompt(PROMPT)

    print("\n--- INSTRUCTIONS ---")
    print("• Move the free camera to see the scene")
    print("• Press ENTER in terminal to start control")
    print("--------------------\n")

    with viewer.launch_passive(model, data) as v:
        input(">>> Press ENTER to start OpenVLA control <<<\n")
        print(">>> RUNNING <<<\n")

        last = 0.0
        while v.is_running():
            mujoco.mj_step(model, data)
            v.sync()

            now = time.time()
            if now - last < 1.0 / FPS:
                continue
            last = now

            # Camera
            copy_viewer_cam(v.cam, render_cam)
            renderer.update_scene(data, camera=render_cam)
            rgb = renderer.render()

            pil_img = Image.fromarray(rgb)
            inputs = processor(prompt, pil_img).to(device, dtype=dtype)

            with torch.no_grad():
                action = vla.predict_action(
                    **inputs,
                    unnorm_key="bridge_orig",
                    do_sample=False,
                )

            action = np.asarray(action, dtype=np.float32).reshape(-1)

            # ---- APPLY ACTION ----
            # Map OpenVLA → joint controls
            joint_delta = JOINT_SCALE * action[:6]
            data.ctrl[:6] += joint_delta

            # Joint 7 = stabilizer
            data.ctrl[6] += 0.05 * action[5]

            # Gripper
            data.ctrl[7] = np.clip(
                data.ctrl[7] + GRIPPER_SCALE * action[6],
                model.actuator_ctrlrange[7, 0],
                model.actuator_ctrlrange[7, 1],
            )

            # Clamp joint controls
            for i in range(7):
                lo, hi = model.actuator_ctrlrange[i]
                data.ctrl[i] = np.clip(data.ctrl[i], lo, hi)

            print("Action:", np.round(action, 3))
            print("Ctrl  :", np.round(data.ctrl, 3))
            print("-" * 40)


if __name__ == "__main__":
    main()

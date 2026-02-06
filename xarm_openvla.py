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

PROMPT = "move to the water bottle"


def make_prompt(instruction: str) -> str:
    return f"In: What action should the robot take to {instruction}?\nOut:"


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
    print("• Move the camera freely using the mouse")
    print("• When the view is good, press ENTER in this terminal")
    print("--------------------\n")

    with viewer.launch_passive(model, data) as v:
        # Let user adjust camera
        input(">>> Press ENTER to start OpenVLA inference <<<\n")

        print(">>> OpenVLA RUNNING <<<\n")

        last = 0.0
        while v.is_running():
            mujoco.mj_step(model, data)
            v.sync()

            now = time.time()
            if now - last < 1.0 / FPS:
                continue
            last = now

            # Copy current free camera
            copy_viewer_cam(v.cam, render_cam)

            # Render
            renderer.update_scene(data, camera=render_cam)
            rgb = renderer.render()
            pil_img = Image.fromarray(rgb)

            # Inference
            inputs = processor(prompt, pil_img).to(device, dtype=dtype)

            with torch.no_grad():
                action = vla.predict_action(
                    **inputs,
                    unnorm_key="bridge_orig",
                    do_sample=False,
                )

            action = np.asarray(action, dtype=np.float32).reshape(-1)

            print("Action:")
            print(f"  dX dY dZ   = {action[0]: .3f} {action[1]: .3f} {action[2]: .3f}")
            print(f"  dRx dRy dRz= {action[3]: .3f} {action[4]: .3f} {action[5]: .3f}")
            print(f"  gripper   = {action[6]: .3f}")
            print("-" * 40)


if __name__ == "__main__":
    main()

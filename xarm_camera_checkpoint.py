import time
import numpy as np
import mujoco
from mujoco import viewer
from PIL import Image
import os

import torch
from transformers import AutoModelForVision2Seq, AutoProcessor


# ---------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------
import os
XML_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ufactory_xarm7", "scene.xml")
MODEL_ID = "openvla/openvla-7b"

RENDER_W, RENDER_H = 640, 480
SCREENSHOT_PATH = "openvla_camera_view.png"

PROMPT = "move to the water bottle"


def make_prompt(instr: str) -> str:
    return f"In: What action should the robot take to {instr}?\nOut:"


def copy_viewer_cam(src: mujoco.MjvCamera, dst: mujoco.MjvCamera):
    """Copy the *free viewer camera* into a renderable camera."""
    dst.type = mujoco.mjtCamera.mjCAMERA_FREE
    dst.lookat[:] = src.lookat
    dst.distance = src.distance
    dst.azimuth = src.azimuth
    dst.elevation = src.elevation


def main():
    # ---- Load MuJoCo ----
    model = mujoco.MjModel.from_xml_path(XML_PATH)
    data = mujoco.MjData(model)
    mujoco.mj_step(model, data)

    renderer = mujoco.Renderer(model, height=RENDER_H, width=RENDER_W)

    # This is the camera OpenVLA will see
    render_cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(render_cam)

    # ---- OpenVLA (only loaded, not used yet) ----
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

    print("\n--- CAMERA CHECK MODE ---")
    print("1. Move the MuJoCo viewer camera freely")
    print("2. Press ENTER to capture what OpenVLA sees")
    print("------------------------\n")

    with viewer.launch_passive(model, data) as v:
        # Let user move camera
        input(">>> Press ENTER to capture OpenVLA camera view <<<\n")

        # ---- CAPTURE EXACT VIEW ----
        copy_viewer_cam(v.cam, render_cam)
        renderer.update_scene(data, camera=render_cam)
        rgb = renderer.render()

        img = Image.fromarray(rgb)
        img.save(SCREENSHOT_PATH)

        print(f"\n✅ Screenshot saved to: {os.path.abspath(SCREENSHOT_PATH)}")
        print(f"Image shape: {rgb.shape}, dtype={rgb.dtype}")
        print("This is EXACTLY what OpenVLA will see.\n")

        # Keep viewer alive so you can visually compare
        print("Viewer will stay open. Ctrl+C to quit.")
        while v.is_running():
            mujoco.mj_step(model, data)
            v.sync()


if __name__ == "__main__":
    main()

import time
import numpy as np
import mujoco
from PIL import Image

import torch
from transformers import AutoModelForVision2Seq, AutoProcessor


# ---- Paths / IDs ----
import os
XML_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "franka_sim", "franka_panda.xml")
MODEL_ID = "openvla/openvla-7b"  # HF model id

# Choose which camera to render from:
# - "third_person" (static)
# - "Franka_wrist_cam" (eye-in-hand)
CAMERA_NAME = "third_person"

# Render resolution (OpenVLA will internally resize/crop via processor)
RENDER_W, RENDER_H = 640, 480

# OpenVLA expects prompts like this
def make_prompt(instruction: str) -> str:
    return f"In: What action should the robot take to {instruction}?\nOut:"


def render_rgb(model: mujoco.MjModel, data: mujoco.MjData, camera_name: str) -> np.ndarray:
    """
    Returns uint8 RGB image (H, W, 3) rendered from a named MuJoCo camera.
    """
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
    if cam_id < 0:
        raise ValueError(f"Camera '{camera_name}' not found. Available cameras: "
                         f"{[mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, i) for i in range(model.ncam)]}")

    renderer = mujoco.Renderer(model, height=RENDER_H, width=RENDER_W)
    renderer.update_scene(data, camera=cam_id)
    rgb = renderer.render()
    return rgb  # uint8


def main():
    # --- Load MuJoCo scene ---
    model = mujoco.MjModel.from_xml_path(XML_PATH)
    data = mujoco.MjData(model)

    # print("\n=== Actuators in this model ===")
    # for i in range(model.nu):
    #     name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
    #     print(f"  actuator_id={i}, name={name}")
    # print("================================\n")


    # Warmup step so everything is initialized
    mujoco.mj_step(model, data)

    # --- Load OpenVLA (HF) ---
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

    # --- Instruction ---
    instruction = "move the gripper to the red cube"
    prompt = make_prompt(instruction)

    # --- Render one frame and run inference ---
    rgb = render_rgb(model, data, CAMERA_NAME)

    t0 = time.time()
    pil_img = Image.fromarray(rgb)
    inputs = processor(prompt, pil_img).to(device, dtype=dtype)

    with torch.no_grad():
        # unnorm_key matters if you want actions in a specific real-robot scale;
        # for MuJoCo, start with a default and just observe magnitudes.
        action = vla.predict_action(**inputs, unnorm_key="bridge_orig", do_sample=False)
    t1 = time.time()

    action = np.array(action, dtype=np.float32).reshape(-1)

    print(f"Camera: {CAMERA_NAME} | Render: {rgb.shape} dtype={rgb.dtype}")
    print(f"Inference time: {t1 - t0:.3f}s")
    print("OpenVLA action (7D):")
    print(f"  dX dY dZ     = {action[0]: .4f} {action[1]: .4f} {action[2]: .4f}")
    print(f"  dRx dRy dRz  = {action[3]: .4f} {action[4]: .4f} {action[5]: .4f}")
    print(f"  gripper      = {action[6]: .4f}")


if __name__ == "__main__":
    main()

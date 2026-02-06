import mujoco
import mujoco.viewer
import time
import numpy as np
import os

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ufactory_xarm7", "scene.xml")

def print_camera(viewer):
    cam = viewer.cam

    print("\n--- CAMERA METRICS ---")
    print(f"lookat     : {np.array(cam.lookat)}")
    print(f"distance   : {cam.distance:.4f}")
    print(f"azimuth    : {cam.azimuth:.2f}")
    print(f"elevation  : {cam.elevation:.2f}")
    print("----------------------")

def main():
    model = mujoco.MjModel.from_xml_path(MODEL_PATH)
    data = mujoco.MjData(model)

    with mujoco.viewer.launch_passive(model, data) as viewer:
        print("\nMove the camera with mouse.")
        print("Camera parameters will print every 1 second.\n")

        last_print = time.time()

        while viewer.is_running():
            mujoco.mj_step(model, data)
            viewer.sync()

            if time.time() - last_print > 1.0:
                print_camera(viewer)
                last_print = time.time()

            time.sleep(0.01)

if __name__ == "__main__":
    main()

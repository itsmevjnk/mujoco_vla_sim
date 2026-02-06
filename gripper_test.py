import time
import mujoco
from mujoco import viewer
import numpy as np
import os

XML_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "franka_sim", "franka_panda.xml")

CONTROL_HZ = 20
OPEN_POS = 0.04      # typical Franka open
CLOSE_POS = 0.0      # typical Franka closed
TOGGLE_EVERY = 2.0   # seconds

def main():
    model = mujoco.MjModel.from_xml_path(XML_PATH)
    data = mujoco.MjData(model)

    print("\n=== Actuators ===")
    for i in range(model.nu):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
        print(f"{i}: {name}")
    print("=================\n")

    # 🔴 CHANGE THIS after you see the printout
    GRIPPER_ACTUATOR_IDS = [
        model.nu - 2,
        model.nu - 1,
    ]

    target = OPEN_POS
    last_toggle = time.time()

    with viewer.launch_passive(model, data) as v:
        last_step = time.time()

        while v.is_running():
            now = time.time()

            # Toggle open / close
            if now - last_toggle > TOGGLE_EVERY:
                target = CLOSE_POS if target == OPEN_POS else OPEN_POS
                print(f"Setting gripper target = {target}")
                last_toggle = now

            # Apply gripper command
            for aid in GRIPPER_ACTUATOR_IDS:
                low, high = model.actuator_ctrlrange[aid]
                data.ctrl[aid] = np.clip(target, low, high)

            mujoco.mj_step(model, data)
            v.sync()

            # Control rate
            sleep = max(0, (1.0 / CONTROL_HZ) - (time.time() - now))
            time.sleep(sleep)

if __name__ == "__main__":
    main()

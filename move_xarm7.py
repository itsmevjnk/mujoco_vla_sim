import time
import numpy as np
import mujoco
from mujoco import viewer
import os

XML_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ufactory_xarm7", "scene.xml")

model = mujoco.MjModel.from_xml_path(XML_PATH)
data = mujoco.MjData(model)

print("nu (actuators):", model.nu)
print("ctrlrange:")
print(model.actuator_ctrlrange)

with viewer.launch_passive(model, data) as v:
    t = 0.0
    dt = model.opt.timestep

    while v.is_running():
        # -------------------------
        # ARM: large, obvious motion
        # -------------------------
        data.ctrl[0] =  2.0 * np.sin(t)        # joint1
        data.ctrl[1] = -1.5 * np.sin(t * 0.8)  # joint2
        data.ctrl[2] =  2.0 * np.sin(t * 1.1)  # joint3
        data.ctrl[3] =  2.5 * np.sin(t * 0.6)  # joint4
        data.ctrl[4] =  2.0 * np.sin(t * 0.9)  # joint5
        data.ctrl[5] =  2.5 * np.sin(t * 0.7)  # joint6
        data.ctrl[6] =  2.0 * np.sin(t * 1.3)  # joint7

        # -------------------------
        # GRIPPER: open / close loop
        # -------------------------
        if int(t) % 4 < 2:
            data.ctrl[7] = 0.0        # open
        else:
            data.ctrl[7] = 255.0      # closed

        mujoco.mj_step(model, data)

        t += dt
        v.sync()
        time.sleep(dt)

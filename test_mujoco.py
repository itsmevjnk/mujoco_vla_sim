import mujoco
from mujoco import viewer

import os
XML_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "franka_sim", "franka_panda.xml")

def main():
    model = mujoco.MjModel.from_xml_path(XML_PATH)
    data = mujoco.MjData(model)

    with viewer.launch_passive(model, data) as v:
        while v.is_running():
            mujoco.mj_step(model, data)
            v.sync()

if __name__ == "__main__":
    main()

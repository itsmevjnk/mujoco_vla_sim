import mujoco
import os

XML_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "franka_sim", "scene.xml")

def main():
    model = mujoco.MjModel.from_xml_path(XML_PATH)

    print("\n=== ACTUATOR INFO ===")
    print(f"Total actuators: {model.nu}\n")

    for i in range(model.nu):
        act_type = model.actuator_trntype[i]
        trnid = model.actuator_trnid[i]
        ctrl_range = model.actuator_ctrlrange[i]

        act_name = mujoco.mj_id2name(
            model, mujoco.mjtObj.mjOBJ_ACTUATOR, i
        )

        # Decode actuator type
        act_type_name = {
            mujoco.mjtTrn.mjTRN_JOINT: "JOINT",
            mujoco.mjtTrn.mjTRN_TENDON: "TENDON",
            mujoco.mjtTrn.mjTRN_SITE: "SITE",
            mujoco.mjtTrn.mjTRN_BODY: "BODY",
        }.get(act_type, f"UNKNOWN({act_type})")

        print(f"Actuator {i}")
        print(f"  name        : {act_name}")
        print(f"  type        : {act_type_name}")
        print(f"  trnid       : {trnid}")
        print(f"  ctrl range  : {ctrl_range}")
        print()

if __name__ == "__main__":
    main()

import time
import numpy as np
import mujoco
from mujoco import viewer

# --------------------------------------------------
# CONFIG
# --------------------------------------------------
XML_PATH = "scene.xml"
DT = 0.002

EE_BODY_NAME = "hand"

ARM_ACTUATORS = [
    "actuator1",
    "actuator2",
    "actuator3",
    "actuator4",
    "actuator5",
    "actuator6",
    "actuator7",
]
GRIPPER_ACTUATOR = "actuator8"

KP = 150.0
KD = 10.0

# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------
model = mujoco.MjModel.from_xml_path(XML_PATH)
data = mujoco.MjData(model)

ee_bid = model.body(EE_BODY_NAME).id

arm_act_ids = np.array([model.actuator(a).id for a in ARM_ACTUATORS])
grip_act_id = model.actuator(GRIPPER_ACTUATOR).id

# --------------------------------------------------
# JACOBIAN BUFFER
# --------------------------------------------------
jacp = np.zeros((3, model.nv))
jacr = np.zeros((3, model.nv))

def compute_dq(target_pos):
    mujoco.mj_jacBody(model, data, jacp, jacr, ee_bid)
    pos = data.body(ee_bid).xpos
    err = target_pos - pos
    J = jacp[:, arm_act_ids]
    dq = np.linalg.pinv(J) @ err
    return dq

# --------------------------------------------------
# TARGETS
# --------------------------------------------------
home_qpos = data.qpos.copy()

pick_pos = np.array([0.45, 0.0, 0.25])
lift_pos = pick_pos + np.array([0.0, 0.0, 0.15])
place_pos = np.array([0.60, 0.30, 0.25])

# --------------------------------------------------
# CONTROL LOOP
# --------------------------------------------------
def step_to(target_pos, steps=800):
    for _ in range(steps):
        dq = compute_dq(target_pos)

        for i, aid in enumerate(arm_act_ids):
            qvel = data.qvel[model.jnt_dofadr[model.actuator_trnid[aid][0]]]
            data.ctrl[aid] = KP * dq[i] - KD * qvel

        mujoco.mj_step(model, data)
        time.sleep(DT)

# --------------------------------------------------
# RUN
# --------------------------------------------------
with viewer.launch_passive(model, data) as v:
    time.sleep(1)

    # Open gripper
    data.ctrl[grip_act_id] = 255
    for _ in range(200):
        mujoco.mj_step(model, data)

    # Move to pick
    step_to(pick_pos)

    # Close gripper
    data.ctrl[grip_act_id] = 0
    for _ in range(200):
        mujoco.mj_step(model, data)

    # Lift
    step_to(lift_pos)

    # Move to place
    step_to(place_pos)

    # Open gripper
    data.ctrl[grip_act_id] = 255
    for _ in range(300):
        mujoco.mj_step(model, data)

    # Back to home (joint space)
    for _ in range(1500):
        data.ctrl[:7] = -50 * (data.qpos[:7] - home_qpos[:7])
        mujoco.mj_step(model, data)

    print("Done.")
    while True:
        mujoco.mj_step(model, data)
        time.sleep(DT)

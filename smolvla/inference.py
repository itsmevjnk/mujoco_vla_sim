import torch
from PIL import Image
import torchvision.transforms as T
import json

from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies.factory import make_pre_post_processors

# ----------------------------
# Config
# ----------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_ID = "lerobot/smolvla_base"
IMAGE_PATH = "image.png"
TASK = "Move to the object"

# ----------------------------
# Load policy
# ----------------------------
policy = SmolVLAPolicy.from_pretrained(MODEL_ID)
policy.to(DEVICE)
policy.eval()

print(f"[INFO] Loaded SmolVLA on {DEVICE}")

print(policy.config)

# ----------------------------
# Create preprocessor (REQUIRED)
# ----------------------------
preprocessor, _ = make_pre_post_processors(
    policy_cfg=policy.config,
    pretrained_path=None,
    dataset_stats=None,   # OK for inference
)

# ----------------------------
# Load image
# ----------------------------
img = Image.open(IMAGE_PATH).convert("RGB")
img = T.Compose([
    T.Resize((256, 256)),
    T.ToTensor(),
])(img).unsqueeze(0).to(DEVICE)

# ----------------------------
# Build RAW batch (LeRobot-style)
# ----------------------------
batch = {
    "observation.images.camera2": img,
    "observation.state": torch.zeros(
        1, policy.config.max_state_dim, device=DEVICE
    ),
    "task": [TASK],   # IMPORTANT: string list
}

# ----------------------------
# Preprocess batch (THIS FIXES EVERYTHING)
# ----------------------------
batch = preprocessor(batch)

# ----------------------------
# Inference (CORRECT API)
# ----------------------------
with torch.no_grad():
    action_chunk = policy.predict_action_chunk(batch)

# ----------------------------
# Prepare output data
# ----------------------------
actions = action_chunk.detach().cpu().numpy()

output_data = {
    "model_id": MODEL_ID,
    "task": TASK,
    "image_path": IMAGE_PATH,
    "device": DEVICE,
    "shape": list(actions.shape),
    "batches": []
}

for b in range(actions.shape[0]):
    batch_data = {
        "batch_index": b,
        "steps": []
    }
    for t in range(actions.shape[1]):
        batch_data["steps"].append({
            "step": t,
            "action": actions[b, t].tolist()
        })
    output_data["batches"].append(batch_data)

# ----------------------------
# Write to JSON file
# ----------------------------
output_file = "smolvla_output_local.json"
with open(output_file, "w") as f:
    json.dump(output_data, f, indent=2)

print(f"\n[INFO] Output saved to {output_file}")
print(f"Shape: {actions.shape}")

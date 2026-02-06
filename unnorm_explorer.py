import torch
from transformers import AutoModelForVision2Seq

MODEL_ID = "openvla/openvla-7b"

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if device == "cuda" else torch.float32

model = AutoModelForVision2Seq.from_pretrained(
    MODEL_ID,
    torch_dtype=dtype,
    trust_remote_code=True,
).to(device)

print("\nAvailable unnorm keys:")
for k in model.config.norm_stats.keys():
    print(" -", k)

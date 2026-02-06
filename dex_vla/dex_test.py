import torch
from transformers import AutoModelForVision2Seq

qwen_path = "models/qwen2-vl-2b-instruct"

model = AutoModelForVision2Seq.from_pretrained(
    qwen_path,
    trust_remote_code=True,
    torch_dtype=torch.float16,
    device_map="cpu",
)

print("✅ Model loaded")

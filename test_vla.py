# test_openvla_infer.py
import torch
from transformers import AutoProcessor, AutoModelForVision2Seq
from PIL import Image

processor = AutoProcessor.from_pretrained(
    "openvla/openvla-7b",
    trust_remote_code=True
)

model = AutoModelForVision2Seq.from_pretrained(
    "openvla/openvla-7b",
    torch_dtype=torch.bfloat16,
    trust_remote_code=True,
    low_cpu_mem_usage=True
).to("cuda")

image = Image.new("RGB", (224, 224), color="gray")
prompt = "In: What action should the robot take to pick up the cube?\nOut:"

inputs = processor(prompt, image).to("cuda", dtype=torch.bfloat16)

with torch.no_grad():
    action = model.predict_action(**inputs, unnorm_key="bridge_orig")

print(action)

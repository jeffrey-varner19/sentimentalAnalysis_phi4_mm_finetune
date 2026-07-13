import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM

MODEL_PATH = "/home/stg02/models/Phi-4-multimodal-instruct"

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    trust_remote_code=True,
    torch_dtype=torch.bfloat16,
    _attn_implementation="eager",
)

# TODO: print every module whose class name is "Linear" — those are LoRA-able
for name, module in model.named_modules():
    if isinstance(module, nn.Linear):
        print(name)

# TODO: separately, print every module name containing "lora" — the adapters that already exist
for name, _ in model.named_modules():
    if "lora" in name.lower():
        print(name)

suffixes = {name.split(".")[-1] for name, m in model.named_modules() if isinstance(m, nn.Linear)}
print(sorted(suffixes))

# TODO: print a count of total params vs trainable params

total = sum(p.numel() for p in model.parameters())
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"{trainable:,} / {total:,} ({100*trainable/total:.2f}%)")

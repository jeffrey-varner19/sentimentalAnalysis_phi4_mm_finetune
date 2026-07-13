import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

MODEL_PATH = "/home/stg02/models/Phi-4-multimodal-instruct"
TRAIN_FILE = "data/meld_train.jsonl"
EVAL_FILE  = "data/meld_dev.jsonl"
OUTPUT_DIR = "outputs/lora-text-v1"

# --- data -------------------------------------------------------------
# TODO: load_dataset("json", data_files={...}) — your jsonl is already
#       messages-format, so TRL can consume it directly.

# --- model ------------------------------------------------------------
# TODO: AutoModelForCausalLM.from_pretrained(...) — same flags as inspect,
#       plus device_map={"": 0} since you have exactly one GPU.
# TODO: AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)

# --- lora -------------------------------------------------------------
peft_config = LoraConfig(
    r=16,               # rank. Your DistilBERT sweep showed flat F1 across
                        # 4/16/64 — but that was a far simpler task. 16 is a
                        # reasonable middle; not worth sweeping first.
    lora_alpha=32,      # scaling. Effective update is scaled by alpha/r,
                        # so alpha=2r is the conventional starting point.
    lora_dropout=0.05,
    target_modules=[],  # TODO: FILL FROM inspect_model.py
    task_type="CAUSAL_LM",
    bias="none",
)

# --- training ---------------------------------------------------------
sft_config = SFTConfig(
    output_dir=OUTPUT_DIR,
    num_train_epochs=1,              # start at 1. See below.
    per_device_train_batch_size=1,   # one GPU, 5.6B params — start tiny
    gradient_accumulation_steps=16,  # effective batch = 1 * 16
    gradient_checkpointing=True,     # trades compute for VRAM
    learning_rate=1e-4,              # LoRA tolerates ~10-100x higher LR than
                                     # full fine-tuning; 1e-4 to 2e-4 is normal
    lr_scheduler_type="cosine",
    warmup_ratio=0.03,
    bf16=True,
    logging_steps=10,
    eval_strategy="steps",
    eval_steps=100,
    save_strategy="steps",
    save_steps=100,
    max_seq_length=512,              # MELD utterances are short; don't pay for
                                     # padding you don't need
    packing=False,
    report_to="none",
    seed=42,
)

# --- go ---------------------------------------------------------------
# TODO: SFTTrainer(model=..., args=sft_config, peft_config=peft_config,
#                  train_dataset=..., eval_dataset=..., processing_class=tokenizer)
# TODO: trainer.train()
# TODO: trainer.save_model(OUTPUT_DIR)   # saves adapter only, ~tens of MB
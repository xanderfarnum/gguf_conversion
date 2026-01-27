from datasets import Dataset
from peft import LoraConfig, get_peft_model
# from peft.utils import prepare_model_for_int8_training
import subprocess
from models import GGUF_PATH,LLAMACPP_PATH,HF_PATH
from models.train import Tokenizer,format_model,train_hf,train_torch

MODEL_NAME = 'llama-3.2-1b'
QTYPE = "Q4_K_M"

#check if already converted, if not convert
#Convert GGUF to HF
cmd = [f"{LLAMACPP_PATH}/convert-gguf-to-hf.py", 
       "--model", f"{GGUF_PATH}/{MODEL_NAME}.{QTYPE}.gguf",
       "--output", f"{HF_PATH}/{MODEL_NAME}.{QTYPE}"]
subprocess.run(cmd, check=True)

# Load base model
model_name = f"{HF_PATH}/{MODEL_NAME}.{QTYPE}"
model = format_model(model_name)

# Prepare for LoRA
# model = prepare_model_for_int8_training(model)

# Configure LoRA
lora_config = LoraConfig(
    r=8, # rank
    lora_alpha=32, # scaling
    target_modules=["q_proj","v_proj"],  # depends on model
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

# Apply LoRA
model = get_peft_model(model, lora_config)

# Create HF Dataset
data = [
    {"prompt": "Q: What is AI?\nA:", "completion": " AI is intelligence by machines."},
    {"prompt": "Translate to French: Hello", "completion": " Bonjour"}
]
dataset = Dataset.from_list(data)

# Tokenize dataset
tokenized_dataset = Tokenizer(model_name).tokenize_dataset(dataset)

# Fine-tune
model = train_hf(model,tokenized_dataset)
model = train_torch(model,tokenized_dataset)

# Merge LoRA weights into the base model
model = model.merge_and_unload()
model.save_pretrained("my_model_finetuned")

# Convert back to GGUF for llama.cpp
#Convert HF to GGUF
cmd = [f"{LLAMACPP_PATH}/scripts/convert-hf-to-gguf.py", 
       "--model", f"{HF_PATH}/{MODEL_NAME}.{QTYPE}",
       "--outfile", f"{GGUF_PATH}/{MODEL_NAME}.{QTYPE}_finetuned.gguf"]
subprocess.run(cmd, check=True)
import torch
import subprocess
from models import GGUF_PATH,LLAMACPP_PATH
from models.train import FineTuner

from transformers import AutoModelForCausalLM

model_name = "NousResearch/Llama-3.2-1B"
ft_model_name = "llama-3.2-1B"
dataset = [
    {"prompt": "Q: What is AI?\nA:", "completion": " AI is intelligence by machines."},
    {"prompt": "Translate to French: Hello", "completion": " Bonjour"}
]

finetuner = FineTuner(model_name,dataset)
finetuner.train_torch()
finetuner.merge_and_save(model_name=ft_model_name)
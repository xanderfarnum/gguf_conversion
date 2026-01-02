import subprocess

model_name = 'rbio-tf'
QTYPE = "Q4_K_M"

QUANTIZER = "/Users/alexanderfarnum/Documents/code/llama.cpp/build/bin/llama-quantize"
BASE_PATH = "/Users/alexanderfarnum/Documents/data/gguf"
MODEL_DIR = f"{BASE_PATH}/{model_name}.fp16.gguf"
OUTFILE = f"{BASE_PATH}/{model_name}.{QTYPE}.gguf"


cmd = [QUANTIZER, MODEL_DIR, OUTFILE, QTYPE]
subprocess.run(cmd, check=True)

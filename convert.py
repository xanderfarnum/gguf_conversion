import subprocess
import sys

model_name = 'rbio-tf'

CONVERTER = "/Users/alexanderfarnum/Documents/code/llama.cpp/convert_hf_to_gguf.py"
MODEL_DIR = f"/Users/alexanderfarnum/Documents/data/{model_name}"
OUTFILE = f"/Users/alexanderfarnum/Documents/data/gguf/{model_name}.fp16.gguf"


def convert():
    cmd = [
        sys.executable,
        CONVERTER,
        MODEL_DIR,
        "--outfile", OUTFILE,
        "--outtype", "f16",
    ]

    subprocess.run(cmd, check=True)

if __name__ == "__main__":
    convert()
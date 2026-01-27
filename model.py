import sys
from pathlib import Path
import subprocess

from huggingface_hub import snapshot_download
from datasets import Dataset,load_dataset
from peft import LoraConfig, get_peft_model
from llama_cpp import Llama

from models import GGUF_PATH,LLAMACPP_PATH,SAFETENSOR_PATH

    
    
class Model:
  def __init__(self,model):
    self.name = model

class LLM(Model):
  """
  Supported qunatization types:
    - "fp16" : full precision - 16 bits
    - "Q4_K_M"
    - ...
  """
  def __init__(self,model,qtype="fp16"):
    from models.train import Tokenizer,FineTuner,format_model,train_hf,train_torch

    super().__init(model)
    self.qtype = qtype
    
  @classmethod
  def pull(cls,
           client:str,
           model:str):
    snapshot_download(
        repo_id=f"{client}/{model}",
        local_dir=f"/Users/alexanderfarnum/Documents/models/safetensors/{model}",
        local_dir_use_symlinks=False
    )
    return cls(model)

  def instantiate(self):    
      self.model = Llama(
          GGUF_PATH= f"{GGUF_PATH}/{self.name}.{self.qtype}.gguf",
          n_ctx=4096,
          n_threads=8,
          n_batch=512,
          verbose=False,
          n_gpu_layers=1
      )
    
  def quantize(self,qtype:str="Q4_K_M"):
    if self.qtype == 'fp16':
      cmd = [f"{LLAMACPP_PATH}/build/bin/llama-quantize", 
            f"{GGUF_PATH}/{self.name}.{self.qtype}.gguf",
            f"{GGUF_PATH}/{self.name}.{qtype}.gguf", 
            qtype]
      subprocess.run(cmd, check=True)
      return Model(mdoel=self.name,qtype=qtype)
    else:
      raise Exception("Input for Model.quantize must be fp16")

  def convert_hf_to_gguf(self):
    cmd = [
        sys.executable,
        f"{LLAMACPP_PATH}/convert_hf_to_gguf.py",
        f"{SAFETENSOR_PATH}/{self.name}.{self.qtype}",
        "--outfile", f"{GGUF_PATH}/{self.name}.{self.qtype}.gguf",
        "--outtype", "f16",
    ]
    subprocess.run(cmd, check=True)
    
  def convert_gguf_to_hf(self,hf_model:str):
    if not Path(f"{SAFETENSOR_PATH}/{self.name}.{qtype}").exists():
      cmd = [f"{LLAMACPP_PATH}/convert-gguf-to-hf.py", 
            "--model", f"{GGUF_PATH}/{self.name}.{qtype}.gguf",
            "--output", hf_model]
      subprocess.run(cmd, check=True)
    
  def fine_tune(self):
    def load_dataset(fpaths:list) -> Dataset:
      return load_dataset(
          "csv",
          data_files=fpaths,
          split="train"
      )
    
  def fine_tune_hf(self,dataset:list):

    dataset = self.fine_tune(dataset_files)

    hf_model = f"{SAFETENSOR_PATH}/{self.name}.{self.qtype}"
    self.convert_gguf_to_hf(hf_model)

    model = format_model(model_name)  # Load base model

    # Configure LoRA
    lora_config = LoraConfig(
        r=8, # rank
        lora_alpha=32, # scaling
        target_modules=["q_proj","v_proj"],  # depends on model
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )

    model = get_peft_model(model, lora_config)  # Apply LoRA



    tokenized_dataset = Tokenizer(model_name).tokenize_dataset(dataset)     # Tokenize dataset

    model = train_hf(model,tokenized_dataset) # Fine-tune
    # model = train_torch(model,tokenized_dataset)

    # Merge LoRA weights into the base model
    model = model.merge_and_unload()
    model.save_pretrained("my_model_finetuned")

    # Convert back to GGUF for llama.cpp
    #Convert HF to GGUF
    cmd = [f"{LLAMACPP_PATH}/scripts/convert-hf-to-gguf.py", 
          "--model", f"{SAFETENSOR_PATH}/{MODEL_NAME}.{qtype}",
          "--outfile", f"{GGUF_PATH}/{MODEL_NAME}.{qtype}_finetuned.gguf"]
    subprocess.run(cmd, check=True)
       
  def fine_tune_local(self,dataset:list):
    model_name = f"{self.name}.{self.qtype}"
    finetuner = FineTuner(self.name,dataset)
    finetuner.train_torch()
    finetuner.merge_and_save(model_name=ft_model_name)
    
  def query(self,
            system_prompt:str,
            query:str):
    self.instantiate()
    full_prompt = f"<|system|>\n{system_prompt}\n<|user|>\n{user_prompt}\n<|assistant|>\n"
    output = self.model(
        full_prompt,
        max_tokens=256,
        temperature=0.0,
        stop=["<|system|>", "<|user|>"]
    )
    response = output["choices"][0]["text"]
    print(response)
    return output

    
class Reranker(Model):
  @classmethod
  def pull(cls,
           client:str,
           model:str):
    snapshot_download(
        repo_id=f"{client}/{model}",
        local_dir=f"/Users/alexanderfarnum/Documents/models/rerankers/{model}",
        local_dir_use_symlinks=False
    )
    return cls(model)
    

Reranker.pull(client="cross-encoder",model="ms-marco-MiniLM-L12-v2")

llama1B = LLM.pull(client="meta-llama",model="Llama-3.2-1B")

dataset_files = ["/Users/alexanderfarnum/Documents/input/dcp/phi_redact/test.csv"]
llama1B_ft = llama1B.fine_tune_local(dataset_files)






system_prompt = """A conversation between a User and a Biologist. The user asks a question, 
                  and the Biologist solves it. The biologist first thinks about the reasoning process in the mind and 
                  then provides the user with the answer. The reasoning process and answer are enclosed within 
                  <think> </think> and <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think> <answer> answer here </answer>. 
                  The Biologist will evaluate each step of this problem, using logical reasoning and evidence from the prompt."""  

query = "Is a knockdown of RNPS1 in rpe1 cells likely to result in differential expression of SPARC? The answer is either yes or no."
    
rbiof16 = Model("rbio-tf")
rbioq4 = Model("rbio-tf",qtype="Q4_K_M")


import sys
from torch.utils.data import DataLoader
from datasets import Dataset as HfDataset
from transformers import DataCollatorForSeq2Seq,DataCollatorForLanguageModeling
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from torch.optim import AdamW
from models import GGUF_PATH,LLAMACPP_PATH,SAFETENSOR_PATH
import subprocess
 

def format_model(model_name):
  return AutoModelForCausalLM.from_pretrained(model_name, device_map="auto")
  
  
class Dataset(HfDataset):
  pass
  

class FineTuner:
  def __init__(self,model_name,dataset,**kwargs):
    self.model_name = model_name
    self.device = torch.device("mps")
    self.model = AutoModelForCausalLM.from_pretrained(self.model_name, dtype=torch.float16).to(self.device)
    self.optimizer = AdamW(self.model.parameters(), lr=3e-4)
    self.dataset = Dataset.from_list(dataset)
    self.tokenizer = AutoTokenizer.from_pretrained(self.model_name,fix_mistral_regex=True)
    self.tokenizer.pad_token = kwargs.pop('pad_token',self.tokenizer.eos_token)
    self.tokenized_dataset = self.tokenize_dataset(self.dataset)

    # Configure LoRA
    self.lora_config = LoraConfig(
        r=8, # rank
        lora_alpha=32, # scaling
        target_modules=["q_proj","v_proj"],  # depends on model
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )

    self.model = get_peft_model(self.model, self.lora_config) # Apply LoRA
    
  def tokenize_batch(self,batch):
      # batch["prompt"] and batch["completion"] are lists
      texts = [p + c for p, c in zip(batch["prompt"], batch["completion"])]
      return self.tokenizer(
          texts,
          truncation=True,
          max_length=16,          # change as needed
          padding="max_length"
      )
    
  def tokenize_dataset(self,dataset):
    return dataset.map(self.tokenize_batch, batched=True)

  
  def __len__(self):
      return len(self.tokenized_dataset)

  def __getitem__(self, idx):
      # convert each field to tensor
      return {
          'input_ids': torch.tensor(self.tokenized_dataset[idx]['input_ids']),
          'attention_mask': torch.tensor(self.tokenized_dataset[idx]['attention_mask']),
          'labels': torch.tensor(self.tokenized_dataset[idx]['input_ids'])  # for causal LM
      }

  def __train(self):
    self.model.train()
    # collator = DataCollatorForSeq2Seq(self.tokenizer, padding=True) # designed for encoder–decoder models
    
    collator = DataCollatorForLanguageModeling(
      tokenizer=self.tokenizer,
      mlm=False,  # causal, not masked, LM
      pad_to_multiple_of=None  # pads sequences to max length in the batch
  )
    self.loader = DataLoader(self, batch_size=2, collate_fn=collator)    
    

  def train_hf(self,model,tokenized_dataset,**kwargs):
    self.__train()
    training_args = TrainingArguments(
        output_dir="./lora_finetuned",
        per_device_train_batch_size=kwargs.pop('batch_size',2),
        learning_rate=3e-4,
        num_train_epochs=3,
        logging_steps=5,
        save_strategy="epoch",
        fp16=True
    )
    trainer = Trainer(
        model=self.model,
        args=training_args,
        train_dataset=tokenized_dataset
    )
    trainer.train()


  def train_custom(self,**kwargs):
    self.__train()

    #can add outer epoch loop - more epochs runs risk of overfitting though LoRa is safer to use more due to fewer trainable parameters
      #<1k samples: 2-5
        # Stop early if loss plateuas or rises
      # 1k-50k samples
        # 1-3 epochs
      # >100k samples
        # 0.1-1 epoch
    for epoch in range(kwargs.pop('num_epochs',3))
      for batch in self.loader:
          batch = {k: v.to(self.device) for k, v in batch.items()}
          labels = batch["input_ids"].clone()
          labels[batch["attention_mask"] == 0] = -100
          outputs = self.model(
              input_ids=batch["input_ids"],
              attention_mask=batch["attention_mask"],
              labels=batch["labels"],
          )
          loss = outputs.loss
          loss.backward()
          self.optimizer.step()
          self.optimizer.zero_grad()
          print("loss:", loss.item())

  def merge_and_save(self,model_name=None):
    if not model_name:
      model_name = self.model_name
    safetensors_name = f"{SAFETENSOR_PATH}/{model_name}-finetuned"
    gguf_name = f"{GGUF_PATH}/{model_name}-finetuned.gguf"
      
    merged_model = self.model.merge_and_unload()  # Merge LoRA weights into the base model
    merged_model.save_pretrained(safetensors_name,safe_serialization=True)
    self.tokenizer.save_pretrained(safetensors_name)
    self.hf_to_gguf(safetensors_name,gguf_name)
  
  def hf_to_gguf(self,safetensors_name,gguf_name):
    subprocess.run([
      sys.executable,
      f"{LLAMACPP_PATH}/convert_hf_to_gguf.py",
      safetensors_name,
      "--outfile",gguf_name
    ], check=True)


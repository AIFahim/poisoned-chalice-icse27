"""QLoRA fine-tune StarCoder2 as a membership classifier on train.csv. Prep script."""
import numpy as np, pandas as pd, torch
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          BitsAndBytesConfig, TrainingArguments, Trainer)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from sklearn.metrics import roc_auc_score
import argparse
ap=argparse.ArgumentParser()
ap.add_argument("--model", default="bigcode/starcoder2-7b")   # 7b default (feasible); try 15b if mem allows
ap.add_argument("--max-length", type=int, default=512)
ap.add_argument("--epochs", type=float, default=1.0)
a=ap.parse_args()
tok=AutoTokenizer.from_pretrained(a.model); tok.pad_token=tok.pad_token or tok.eos_token
bnb=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
model=AutoModelForSequenceClassification.from_pretrained(a.model, num_labels=2, quantization_config=bnb, device_map="auto")
model.config.pad_token_id=tok.pad_token_id
model=prepare_model_for_kbit_training(model)
lora=LoraConfig(r=16,lora_alpha=32,lora_dropout=0.05,bias="none",task_type="SEQ_CLS",
                target_modules=["q_proj","k_proj","v_proj","o_proj"], modules_to_save=["score"])
model=get_peft_model(model,lora); model.print_trainable_parameters()
tr=pd.read_csv("/home/people/25275311/mia/data/train.csv"); tr["label"]=(tr["membership"]=="member").astype(int)
va=pd.read_csv("/home/people/25275311/mia/data/validation.csv"); va_lab=va.dropna(subset=["membership"]).copy(); va_lab["label"]=(va_lab["membership"]=="member").astype(int)
from datasets import Dataset
def tok_fn(b): return tok(b["content"], truncation=True, max_length=a.max_length)
dtr=Dataset.from_pandas(tr[["content","label"]]).map(tok_fn,batched=True)
dva=Dataset.from_pandas(va_lab[["content","label"]]).map(tok_fn,batched=True)
from transformers import DataCollatorWithPadding
def metric(p):
    import numpy as np; s=torch.softmax(torch.tensor(p.predictions),-1)[:,1].numpy()
    return {"auc": roc_auc_score(p.label_ids, s)}
args=TrainingArguments(output_dir="/scratch/25275311/ft_out", per_device_train_batch_size=4,
    gradient_accumulation_steps=4, num_train_epochs=a.epochs, learning_rate=5e-5, max_grad_norm=1.0, fp16=True,
    eval_strategy="steps", eval_steps=500, save_strategy="steps", save_steps=500, save_total_limit=3, logging_steps=50, report_to=[])
trn=Trainer(model=model,args=args,train_dataset=dtr,eval_dataset=dva,
            data_collator=DataCollatorWithPadding(tok),compute_metrics=metric)
import os
trn.train(resume_from_checkpoint=os.path.isdir("/scratch/25275311/ft_out") and any(d.startswith("checkpoint") for d in os.listdir("/scratch/25275311/ft_out"))); print("EVAL:", trn.evaluate(), flush=True)
model.save_pretrained("/scratch/25275311/ft_adapter"); tok.save_pretrained("/scratch/25275311/ft_adapter"); print("saved LoRA adapter", flush=True)
# predict all validation rows -> submission
dall=Dataset.from_pandas(va[["content"]]).map(tok_fn,batched=True)
pred=trn.predict(dall); s=torch.softmax(torch.tensor(pred.predictions),-1)[:,1].numpy()
va[["sample_id"]].assign(membership_score=s).to_csv("/home/people/25275311/mia/sub_finetune.csv",index=False)
print("FT_DONE wrote sub_finetune.csv",flush=True)

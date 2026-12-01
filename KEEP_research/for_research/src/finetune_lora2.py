"""Stronger QLoRA fine-tune of StarCoder2-15b as a membership classifier.

Run 1 (finetune_lora.py) was deliberately conservative and plateaued: LoRA r=16 on q/k/v/o only,
1 epoch, eval AUC 0.6955 -> 0.8410 with the final 65 steps worth +0.0001. Its probe (`ft2`, 0.8943)
plus the fusion probe are ~85% of our winning driver, so lifting the backbone lifts the driver.

Changes, all capacity rather than schedule (the schedule was already saturated):
  r 16 -> 64, alpha 32 -> 128        more adapter capacity
  + c_fc, c_proj                     adapt the MLP block, not just attention
  1 -> 2 epochs                      with per-checkpoint eval so we can pick the best, not the last
  save_total_limit=None              run 1 rotated away steps 1000/1500/2000 permanently; keep all
"""
import numpy as np, pandas as pd, torch, argparse, os
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          BitsAndBytesConfig, TrainingArguments, Trainer, DataCollatorWithPadding)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from sklearn.metrics import roc_auc_score
from datasets import Dataset
ap=argparse.ArgumentParser()
ap.add_argument("--model", default="bigcode/starcoder2-15b")
ap.add_argument("--max-length", type=int, default=512)
ap.add_argument("--epochs", type=float, default=2.0)
ap.add_argument("--rank", type=int, default=64)
ap.add_argument("--out", default="/scratch/25275311/ft2_out")
a=ap.parse_args()
tok=AutoTokenizer.from_pretrained(a.model); tok.pad_token=tok.pad_token or tok.eos_token
bnb=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
model=AutoModelForSequenceClassification.from_pretrained(a.model, num_labels=2,
        quantization_config=bnb, device_map="auto")
model.config.pad_token_id=tok.pad_token_id
model=prepare_model_for_kbit_training(model)
lora=LoraConfig(r=a.rank, lora_alpha=2*a.rank, lora_dropout=0.05, bias="none", task_type="SEQ_CLS",
                target_modules=["q_proj","k_proj","v_proj","o_proj","c_fc","c_proj"],
                modules_to_save=["score"])
model=get_peft_model(model,lora); model.print_trainable_parameters()
tr=pd.read_csv("/home/people/25275311/mia/data/train.csv"); tr["label"]=(tr["membership"]=="member").astype(int)
va=pd.read_csv("/home/people/25275311/mia/data/validation.csv")
va_lab=va.dropna(subset=["membership"]).copy(); va_lab["label"]=(va_lab["membership"]=="member").astype(int)
def tok_fn(b): return tok(b["content"], truncation=True, max_length=a.max_length)
dtr=Dataset.from_pandas(tr[["content","label"]]).map(tok_fn,batched=True)
dva=Dataset.from_pandas(va_lab[["content","label"]]).map(tok_fn,batched=True)
def metric(p):
    s=torch.softmax(torch.tensor(p.predictions),-1)[:,1].numpy()
    return {"auc": roc_auc_score(p.label_ids, s)}
args=TrainingArguments(output_dir=a.out, per_device_train_batch_size=4, gradient_accumulation_steps=4,
    num_train_epochs=a.epochs, learning_rate=5e-5, max_grad_norm=1.0, fp16=True,
    eval_strategy="steps", eval_steps=1000, save_strategy="steps", save_steps=1000,
    save_total_limit=None, logging_steps=100, report_to=[],
    load_best_model_at_end=True, metric_for_best_model="auc", greater_is_better=True)
trn=Trainer(model=model,args=args,train_dataset=dtr,eval_dataset=dva,
            data_collator=DataCollatorWithPadding(tok),compute_metrics=metric)
resume=os.path.isdir(a.out) and any(d.startswith("checkpoint") for d in os.listdir(a.out))
trn.train(resume_from_checkpoint=resume)
print("EVAL:", trn.evaluate(), flush=True)
model.save_pretrained("/scratch/25275311/ft2_adapter"); tok.save_pretrained("/scratch/25275311/ft2_adapter")
print("saved LoRA adapter (best checkpoint loaded)", flush=True)
dall=Dataset.from_pandas(va[["content"]]).map(tok_fn,batched=True)
pred=trn.predict(dall); s=torch.softmax(torch.tensor(pred.predictions),-1)[:,1].numpy()
va[["sample_id"]].assign(membership_score=s).to_csv("/home/people/25275311/mia/sub_finetune2.csv",index=False)
print("FT2_DONE wrote sub_finetune2.csv", flush=True)

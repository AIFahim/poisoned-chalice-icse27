"""FULL fine-tune (no LoRA, no quantisation) of a latest-generation Qwen3.5 model.

Why this model: full FT costs ~10 bytes/param with 8-bit Adam, so 27B needs ~320GB against a
192GB ceiling (QOS caps us at 4 GPUs) and 9B needs ~90GB against a 48GB card. 4B (~40GB) is the
largest newest-gen model that can be FULLY fine-tuned here. Every weight moves, not 1.2% of them.

Differences from the LoRA recipe that matter: bf16 (fp16 overflows without loss scaling on full
FT), lr 1e-5 rather than 5e-5 (5e-5 on all weights diverges), and 8-bit Adam to fit the optimiser.
"""
import argparse,os,torch,pandas as pd,numpy as np
from transformers import (AutoTokenizer,AutoModelForSequenceClassification,
                          TrainingArguments,Trainer,DataCollatorWithPadding)
from sklearn.metrics import roc_auc_score
from datasets import Dataset
ap=argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
ap.add_argument("--max-length", type=int, default=512)
ap.add_argument("--epochs", type=float, default=1.0)
ap.add_argument("--batch", type=int, default=2)
ap.add_argument("--accum", type=int, default=8)
ap.add_argument("--lr", type=float, default=1e-5)
ap.add_argument("--out", required=True)
ap.add_argument("--save", required=True)
ap.add_argument("--sub", required=True)
a=ap.parse_args()
tok=AutoTokenizer.from_pretrained(a.model); tok.pad_token=tok.pad_token or tok.eos_token
model=AutoModelForSequenceClassification.from_pretrained(a.model, num_labels=2, dtype=torch.bfloat16)
model.config.pad_token_id=tok.pad_token_id
# Qwen3.5 nests a text_config and the seq-cls forward reads pad_token_id from THERE.
if getattr(model.config,"text_config",None) is not None:
    model.config.text_config.pad_token_id=tok.pad_token_id
model.config.use_cache=False
n_all=sum(p.numel() for p in model.parameters())
n_tr=sum(p.numel() for p in model.parameters() if p.requires_grad)
print("FULL FT: trainable %d / %d = %.2f%%"%(n_tr,n_all,100*n_tr/n_all), flush=True)
tr=pd.read_csv("/home/people/25275311/mia/data/train.csv"); tr["label"]=(tr["membership"]=="member").astype(int)
va=pd.read_csv("/home/people/25275311/mia/data/validation.csv")
va_lab=va.dropna(subset=["membership"]).copy(); va_lab["label"]=(va_lab["membership"]=="member").astype(int)
def tok_fn(b): return tok(b["content"], truncation=True, max_length=a.max_length)
dtr=Dataset.from_pandas(tr[["content","label"]]).map(tok_fn,batched=True).rename_column("label","labels")
dva=Dataset.from_pandas(va_lab[["content","label"]]).map(tok_fn,batched=True).rename_column("label","labels")
def metric(p):
    s=torch.softmax(torch.tensor(p.predictions,dtype=torch.float32),-1)[:,1].numpy()
    return {"auc": roc_auc_score(p.label_ids, s)}
args=TrainingArguments(output_dir=a.out, per_device_train_batch_size=a.batch,
    gradient_accumulation_steps=a.accum, per_device_eval_batch_size=a.batch,
    num_train_epochs=a.epochs, learning_rate=a.lr, max_grad_norm=1.0,
    bf16=True, gradient_checkpointing=True, optim="adamw_bnb_8bit",
    warmup_steps=92, lr_scheduler_type="cosine",   # transformers 5.x dropped warmup_ratio; 3%% of 3065
    eval_strategy="steps", eval_steps=500, save_strategy="steps", save_steps=500,
    save_total_limit=None, logging_steps=50, report_to=[],
    load_best_model_at_end=True, metric_for_best_model="auc", greater_is_better=True,
    label_names=["labels"])
trn=Trainer(model=model,args=args,train_dataset=dtr,eval_dataset=dva,
            data_collator=DataCollatorWithPadding(tok),compute_metrics=metric)
resume=os.path.isdir(a.out) and any(d.startswith("checkpoint") for d in os.listdir(a.out))
trn.train(resume_from_checkpoint=resume)
print("EVAL:", trn.evaluate(), flush=True)
trn.save_model(a.save); tok.save_pretrained(a.save)
print("saved FULL model to",a.save, flush=True)
dall=Dataset.from_pandas(va[["content"]]).map(tok_fn,batched=True)
pred=trn.predict(dall); s=torch.softmax(torch.tensor(pred.predictions,dtype=torch.float32),-1)[:,1].numpy()
va[["sample_id"]].assign(membership_score=s).to_csv(a.sub,index=False)
print("FULLFT_DONE wrote",a.sub, flush=True)

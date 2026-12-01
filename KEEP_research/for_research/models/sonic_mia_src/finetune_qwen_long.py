# Every fine-tune and every extraction so far has truncated at 512 tokens. The data is source
# files, so 512 cuts off most of them: any membership signal past that point has never been seen.
# This is the same backbone/rank/targets as finetune_qwen.py (eval AUC 0.9217) with ONLY the
# context length changed, so a difference is attributable to context alone.
import argparse,os,torch,pandas as pd,numpy as np
from transformers import (AutoTokenizer,AutoModelForSequenceClassification,BitsAndBytesConfig,
                          TrainingArguments,Trainer,DataCollatorWithPadding)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from sklearn.metrics import roc_auc_score
from datasets import Dataset
ap=argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-32B")
ap.add_argument("--max-length", type=int, default=2048)
ap.add_argument("--epochs", type=float, default=1.0)
ap.add_argument("--rank", type=int, default=64)
ap.add_argument("--batch", type=int, default=1)
ap.add_argument("--accum", type=int, default=16)
ap.add_argument("--out", required=True)
ap.add_argument("--adapter", required=True)
ap.add_argument("--sub", required=True)
# Checkpointing costs ~3x here (24s/it vs ~8s/it), and is only needed for long context:
# the original 512/bs4 run fit a LARGER 32B model without it. Off unless asked for.
ap.add_argument("--grad-ckpt", type=int, default=1)
# MoE: targeting gate/up/down_proj would attach a LoRA to EVERY expert (512 x 48 layers).
# Attention-only keeps the adapter small and is shared across all experts.
ap.add_argument("--dtype", default="auto", choices=["fp16","bf16","auto"])
ap.add_argument("--targets", default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")
a=ap.parse_args()
_bf16_ok = torch.cuda.is_available() and getattr(torch.cuda, "is_bf16_supported", lambda: False)()
if a.dtype == "auto":
    a.dtype = "bf16" if _bf16_ok else "fp16"
elif a.dtype == "bf16" and not _bf16_ok:
    print("WARN bf16 requested but unsupported here -> falling back to fp16", flush=True)
    a.dtype = "fp16"
print("dtype:", a.dtype, "| bf16_supported:", _bf16_ok, flush=True)
tok=AutoTokenizer.from_pretrained(a.model); tok.pad_token=tok.pad_token or tok.eos_token
bnb=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=(torch.bfloat16 if a.dtype=="bf16" else torch.float16),
        bnb_4bit_use_double_quant=True)
model=AutoModelForSequenceClassification.from_pretrained(a.model, num_labels=2,
        quantization_config=bnb, device_map="auto")
model.config.pad_token_id=tok.pad_token_id
# Qwen3.5 nests a text_config and the seq-cls forward reads pad_token_id from THERE;
# setting only the top-level config leaves it None -> "Cannot handle batch sizes > 1".
if hasattr(model.config,"text_config") and model.config.text_config is not None:
    model.config.text_config.pad_token_id=tok.pad_token_id
model=prepare_model_for_kbit_training(model, use_gradient_checkpointing=bool(a.grad_ckpt))
if a.grad_ckpt: model.enable_input_require_grads()   # checkpointing needs a grad-requiring input or nothing backprops
lora=LoraConfig(r=a.rank, lora_alpha=2*a.rank, lora_dropout=0.05, bias="none", task_type="SEQ_CLS",
                target_modules=[t for t in a.targets.split(",") if t],
                modules_to_save=["score"])
model=get_peft_model(model,lora); model.print_trainable_parameters()
tr=pd.read_csv("/home/people/25275311/mia/data/train.csv"); tr["label"]=(tr["membership"]=="member").astype(int)
va=pd.read_csv("/home/people/25275311/mia/data/validation.csv")
va_lab=va.dropna(subset=["membership"]).copy(); va_lab["label"]=(va_lab["membership"]=="member").astype(int)
def tok_fn(b): return tok(b["content"], truncation=True, max_length=a.max_length)
dtr=Dataset.from_pandas(tr[["content","label"]]).map(tok_fn,batched=True).rename_column("label","labels")
dva=Dataset.from_pandas(va_lab[["content","label"]]).map(tok_fn,batched=True).rename_column("label","labels")
def metric(p):
    pr=np.asarray(p.predictions, dtype=np.float32)
    # A few NaN logits must not abort training; replace them with a neutral score so the
    # epoch still yields a usable AUC (and report how many were hit).
    bad=~np.isfinite(pr).all(axis=1)
    if bad.any(): print("WARN %d/%d eval rows had non-finite logits"%(bad.sum(),len(pr)), flush=True)
    pr=np.nan_to_num(pr, nan=0.0, posinf=0.0, neginf=0.0)
    s=torch.softmax(torch.tensor(pr),-1)[:,1].numpy()
    s=np.nan_to_num(s, nan=0.5)
    return {"auc": roc_auc_score(p.label_ids, s)}
args=TrainingArguments(output_dir=a.out, per_device_train_batch_size=a.batch,
    gradient_accumulation_steps=a.accum, per_device_eval_batch_size=a.batch,
    num_train_epochs=a.epochs, learning_rate=5e-5, max_grad_norm=1.0,
    fp16=(a.dtype=="fp16"), bf16=(a.dtype=="bf16"),
    gradient_checkpointing=bool(a.grad_ckpt),
    eval_strategy="steps", eval_steps=500, save_strategy="steps", save_steps=500,
    save_total_limit=None, logging_steps=100, report_to=[],
    load_best_model_at_end=True, metric_for_best_model="auc", greater_is_better=True,
    label_names=["labels"])
trn=Trainer(model=model,args=args,train_dataset=dtr,eval_dataset=dva,
            data_collator=DataCollatorWithPadding(tok),compute_metrics=metric)
resume=os.path.isdir(a.out) and any(d.startswith("checkpoint") for d in os.listdir(a.out))
trn.train(resume_from_checkpoint=resume)
print("EVAL:", trn.evaluate(), flush=True)
model.save_pretrained(a.adapter); tok.save_pretrained(a.adapter)
print("saved LoRA adapter (best checkpoint loaded)", flush=True)
dall=Dataset.from_pandas(va[["content"]]).map(tok_fn,batched=True)
pred=trn.predict(dall); s=torch.softmax(torch.tensor(pred.predictions),-1)[:,1].numpy()
va[["sample_id"]].assign(membership_score=s).to_csv(a.sub,index=False)
print("QWLONG_DONE wrote", a.sub, flush=True)

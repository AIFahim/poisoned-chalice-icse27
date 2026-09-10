"""Stage 2 driver: featurise, train both probes at runtime, blend, write submission.csv."""
import os, sys, numpy as np, pandas as pd, torch
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from stage2_pipeline import resolve_model_path, load_target, featurize, fit_probe, gpu_sanity, BLEND_W
from sklearn.metrics import roc_auc_score, roc_curve
from scipy.stats import rankdata

def data_dir():
    for d in ("/kaggle/input/competitions/poisoned-chalice-icse27",
              "/kaggle/input/poisoned-chalice-icse27",
              "/home/people/25275311/mia/data"):
        if os.path.exists(os.path.join(d,"validation.csv")): return d
    raise SystemExit("could not locate competition data")

def main(limit_train=None):
    D=data_dir(); print("[data]",D,flush=True)
    train=pd.read_csv(os.path.join(D,"train.csv"))
    val=pd.read_csv(os.path.join(D,"validation.csv"))
    if limit_train: train=train.iloc[:limit_train].reset_index(drop=True)
    print("[data] train",train.shape,"val",val.shape,flush=True)
    dev,dt=gpu_sanity()
    import stage2_pipeline as _sp; _sp.PROBE_DEV=dev
    path=resolve_model_path(); tok,model,layers,H=load_target(path, dev, dt)

    Xtr=featurize(train["content"].tolist(),tok,model,layers,H,"train")
    Xv =featurize(val["content"].tolist(),  tok,model,layers,H,"val")
    ytr=(train["membership"]=="member").astype(np.float32).values
    lab=val["membership"].notna().values
    yv=(val.loc[lab,"membership"]=="member").astype(np.float32).values

    # (1) data-rich probe: all of train.csv PLUS the labeled validation rows (test-distribution)
    Xa=np.vstack([Xtr,Xv[lab]]).astype(np.float32)
    ya=np.concatenate([ytr,yv])
    pred_rich,h1=fit_probe(Xa,ya,seed=0)
    # (2) small probe on the labeled validation rows only -- the high-novelty / low-FPR component
    pred_nov,h2=fit_probe(Xv[lab].astype(np.float32),yv,seed=1,hidden=256,patience=25)
    print("[probe] rich holdout AUC=%.4f | novelty-probe holdout AUC=%.4f"%(h1,h2),flush=True)

    s_rich=pred_rich(Xv.astype(np.float32)); s_nov=pred_nov(Xv.astype(np.float32))
    score=BLEND_W*rankdata(s_rich)+(1-BLEND_W)*rankdata(s_nov)
    assert np.isfinite(score).all() and len(score)==len(val), "rule 03: every file must be scored"
    out=pd.DataFrame({"sample_id":val["sample_id"],"membership_score":score})
    out.to_csv("submission.csv",index=False)
    print("[out] submission.csv rows",len(out),flush=True)
    if lab.sum():
        def tpr_at(t,s,y):
            f,tp,_=roc_curve(y,s); ok=f<=t
            return float(tp[ok].max()) if ok.any() else 0.0
        # NOTE: the novelty probe trains on these rows, so this is optimistic, not an honest estimate
        print("[sanity, LEAKY] blend AUC=%.4f rich-only AUC=%.4f TPR@1%%=%.4f"
              %(roc_auc_score(yv,score[lab]),roc_auc_score(yv,s_rich[lab]),tpr_at(0.01,s_rich[lab],yv)),flush=True)
    print("STAGE2_DONE",flush=True)

if __name__=="__main__":
    main(limit_train=int(sys.argv[1]) if len(sys.argv)>1 else None)

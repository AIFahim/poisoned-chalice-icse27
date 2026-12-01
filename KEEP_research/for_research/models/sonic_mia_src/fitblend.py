import pandas as pd, numpy as np, sys
sys.path.insert(0,"/home/people/25275311/mia/src")
from metric import evaluate
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
d3=pd.read_csv("/home/people/25275311/mia/scores_submit_all.csv")
d7=pd.read_csv("/home/people/25275311/mia/scores_submit_7b.csv")
d15=pd.read_csv("/home/people/25275311/mia/scores_submit_15b.csv")
m=d3[["sample_id","membership","neg_loss","mink20","mink20pp"]].rename(columns={"neg_loss":"nl_3","mink20":"mk_3","mink20pp":"pp_3"})
m=m.merge(d7[["sample_id","neg_loss","mink20"]].rename(columns={"neg_loss":"nl_7","mink20":"mk_7"}),on="sample_id")
m=m.merge(d15[["sample_id","neg_loss","mink20","mink20pp"]].rename(columns={"neg_loss":"nl_15","mink20":"mk_15","mink20pp":"pp_15"}),on="sample_id")
m["d_15_3"]=m["nl_15"]-m["nl_3"]; m["d_15_7"]=m["nl_15"]-m["nl_7"]; m["d_7_3"]=m["nl_7"]-m["nl_3"]
m["dmk_15_3"]=m["mk_15"]-m["mk_3"]
feats=["nl_3","mk_3","pp_3","nl_7","mk_7","nl_15","mk_15","pp_15","d_15_3","d_15_7","d_7_3","dmk_15_3"]
m=m.dropna(subset=feats)
lab=m.dropna(subset=["membership"]).copy(); lab["label"]=(lab["membership"]=="member").astype(int)
X=lab[feats].values; y=lab["label"].values
Xs=StandardScaler().fit_transform(X)
oof=np.zeros(len(y))
for tr,te in StratifiedKFold(5,shuffle=True,random_state=0).split(Xs,y):
    lr=LogisticRegression(max_iter=2000,C=0.5).fit(Xs[tr],y[tr]); oof[te]=lr.predict_proba(Xs[te])[:,1]
print("logistic 5-fold OOF AUC: %.4f  (beat 0.6794 to submit)"%roc_auc_score(y,oof))
# also: just the 2 winning feats
for sub in [["mk_15","d_15_3"],["mk_15","d_15_3","dmk_15_3"],["mk_15","nl_15","d_15_3"]]:
    Xi=StandardScaler().fit_transform(lab[sub].values); o=np.zeros(len(y))
    for tr,te in StratifiedKFold(5,shuffle=True,random_state=0).split(Xi,y):
        o[te]=LogisticRegression(max_iter=2000).fit(Xi[tr],y[tr]).predict_proba(Xi[te])[:,1]
    print("  LR",sub,"OOF AUC=%.4f"%roc_auc_score(y,o))
# fit on all labeled, predict all rows, save
lr=LogisticRegression(max_iter=2000,C=0.5).fit(Xs,y)
sc=StandardScaler().fit(X)
allpred=lr.predict_proba(sc.transform(m[feats].values))[:,1]
m["membership_score"]=allpred
m[["sample_id","membership_score"]].to_csv("/home/people/25275311/mia/sub_logistic.csv",index=False)
print("wrote sub_logistic.csv")

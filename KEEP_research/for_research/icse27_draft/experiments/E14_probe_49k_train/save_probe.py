import numpy as np, pandas as pd, torch, torch.nn as nn, json
X=np.load("/scratch/25275311/act_trainfull_15b.npy").astype(np.float32)
m=pd.read_csv("/scratch/25275311/act_trainfull_15b_meta.csv"); y=(m["membership"]=="member").astype(np.float32).values
dev=torch.device("cuda" if torch.cuda.is_available() else "cpu")
mu=X.mean(0); sd=X.std(0)+1e-6; Xs=(X-mu)/sd
Xt=torch.tensor(Xs).to(dev); yt=torch.tensor(y).to(dev); D=X.shape[1]
torch.manual_seed(0)
net=nn.Sequential(nn.Linear(D,1024),nn.ReLU(),nn.Dropout(0.4),nn.Linear(1024,1)).to(dev)
opt=torch.optim.AdamW(net.parameters(),lr=1e-3,weight_decay=1e-4); lf=nn.BCEWithLogitsLoss()
for ep in range(40):
    net.train()
    for bi in range(0,len(Xt),4096):
        opt.zero_grad(); l=lf(net(Xt[bi:bi+4096]).squeeze(1),yt[bi:bi+4096]); l.backward(); opt.step()
torch.save({"state_dict":net.state_dict(),"mu":mu,"sd":sd,"arch":"Linear(D,1024)-ReLU-Dropout0.4-Linear(1024,1)","layers":[10,20,30,40],"model":"starcoder2-15b","pooling":"mean"}, "/scratch/25275311/probe_49k_15b.pt")
print("saved probe_49k_15b.pt", flush=True)

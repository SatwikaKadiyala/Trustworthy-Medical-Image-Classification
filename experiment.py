"""Educational research benchmark. Not a clinical diagnostic system."""
import argparse
import json
from pathlib import Path
import random
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             roc_auc_score, brier_score_loss, log_loss)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

CONDITIONS = ("clean", "noise_0.10", "blur_2", "contrast_0.50", "resolution_16")

def corrupt(image, condition, seed):
    image = image.convert("RGB")
    if condition == "clean":
        return image
    if condition.startswith("noise"):
        a = np.asarray(image, dtype=np.float32) / 255
        rng = np.random.default_rng(seed)
        return Image.fromarray(np.uint8(np.clip(a + rng.normal(0, .10, (*a.shape[:2], 1)), 0, 1) * 255))
    if condition.startswith("blur"):
        return image.filter(ImageFilter.GaussianBlur(2))
    if condition.startswith("contrast"):
        return ImageEnhance.Contrast(image).enhance(.5)
    if condition.startswith("resolution"):
        return image.resize((16,16), Image.Resampling.BILINEAR).resize(image.size, Image.Resampling.BILINEAR)
    raise ValueError(condition)

def calibration(y, p, bins=10):
    conf = np.maximum(p, 1-p)
    correct = ((p >= .5) == y).astype(float)
    ids = np.minimum(np.floor(conf*bins).astype(int), bins-1)
    rows = []
    ece = 0.
    for i in range(bins):
        m = ids == i
        if m.any():
            a, c = correct[m].mean(), conf[m].mean()
            ece += m.mean() * abs(a-c)
            rows.append((float(c), float(a), int(m.sum())))
    return float(ece), rows

def score(y, p):
    pred = (p >= .5).astype(int)
    conf = np.maximum(p, 1-p)
    accepted = conf >= .8
    return dict(accuracy=accuracy_score(y,pred),
                balanced_accuracy=balanced_accuracy_score(y,pred),
                macro_f1=f1_score(y,pred,average="macro",zero_division=0),
                auroc=roc_auc_score(y,p) if len(np.unique(y))==2 else None,
                brier=brier_score_loss(y,p), nll=log_loss(y,p,labels=[0,1]),
                ece=calibration(y,p)[0], coverage_at_0_8=accepted.mean(),
                selective_accuracy_at_0_8=accuracy_score(y[accepted],pred[accepted]) if accepted.any() else None)

def self_test():
    im=Image.fromarray(np.full((64,64),128,np.uint8))
    for c in CONDITIONS:
        assert corrupt(im,c,42).size==(64,64)
    assert np.array_equal(np.asarray(corrupt(im,"noise_0.10",42)),np.asarray(corrupt(im,"noise_0.10",42)))
    assert abs(calibration(np.array([0,1]),np.array([.1,.9]))[0]-.1)<1e-8
    assert score(np.array([0,1]),np.array([.1,.9]))["accuracy"]==1
    print("Corruption, reproducibility, and metric self-tests passed.")

def run(args):
    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset, DataLoader
    from torchvision import models, transforms
    import medmnist

    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark=False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    root=Path(args.data); root.mkdir(parents=True,exist_ok=True)
    raw={s:medmnist.PneumoniaMNIST(split=s,root=str(root),size=64,download=True)
         for s in ("train","val","test")}
    norm=transforms.Normalize((.485,.456,.406),(.229,.224,.225))
    preprocess=transforms.Compose([transforms.Resize((args.image_size,args.image_size)),transforms.ToTensor(),norm])

    class Samples(Dataset):
        def __init__(self, split, condition="clean"):
            self.source=raw[split]
            self.condition=condition
        def __len__(self):return len(self.source)
        def __getitem__(self,i):
            image,label=self.source[i]
            img=corrupt(image,self.condition,args.seed+i)
            return preprocess(img),int(np.asarray(label).reshape(-1)[0])

    def loader(split, condition="clean", shuffle=False, epoch=0):
        return DataLoader(Samples(split,condition),batch_size=args.batch_size,
                          shuffle=shuffle,num_workers=0,generator=torch.Generator().manual_seed(args.seed+epoch))

    def make_model(name):
        if name=="resnet50":
            m=models.resnet50(weights=models.ResNet50_Weights.DEFAULT if args.pretrained else None)
            m.fc=nn.Linear(m.fc.in_features,2)
        else:
            m=models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT if args.pretrained else None)
            m.classifier[1]=nn.Linear(m.classifier[1].in_features,2)
        return m.to(device)

    def predict(m,dl):
        m.eval(); zs=[]; ys=[]
        with torch.inference_mode():
            for x,y in dl:
                zs.append(m(x.to(device)).cpu()); ys.append(y)
        return torch.cat(zs),torch.cat(ys)

    def calibrate(z,y):
        # Optimize a single positive temperature on validation labels only.
        log_t=torch.zeros((),requires_grad=True)
        opt=torch.optim.LBFGS([log_t],lr=.1,max_iter=50,line_search_fn="strong_wolfe")
        def closure():
            opt.zero_grad()
            loss=nn.functional.cross_entropy(z/log_t.exp().clamp(.05,20),y)
            loss.backward(); return loss
        opt.step(closure)
        return float(log_t.detach().exp().clamp(.05,20))

    def save_cam(m,name,condition):
        image,label=raw["test"][0]
        image=corrupt(image,condition,args.seed)
        x=preprocess(image).unsqueeze(0).to(device)
        activation={}
        layer=m.layer4[-1] if name=="resnet50" else m.features[-1]
        def hook(module,inp,out):
            activation["value"]=out;out.retain_grad()
        handle=layer.register_forward_hook(hook)
        try:
            m.eval();m.zero_grad(set_to_none=True)
            z=m(x);k=int(z.argmax(1).item());z[0,k].backward()
            a=activation["value"].detach()[0];g=activation["value"].grad[0]
            cam=(a*g.mean((1,2),keepdim=True)).sum(0).relu().cpu().numpy()
            cam=(cam-cam.min())/(cam.max()-cam.min()+1e-8)
            cam=np.asarray(Image.fromarray(np.uint8(cam*255)).resize(image.size,Image.Resampling.BILINEAR))/255
            fig,ax=plt.subplots(figsize=(4,4));ax.imshow(image);ax.imshow(cam,cmap="jet",alpha=.35)
            ax.set_title(f"{name}: predicted class {k} (illustrative)");ax.axis("off")
            fig.tight_layout();fig.savefig(out/f"{name}_{condition}_gradcam.png",dpi=150);plt.close(fig)
        finally:
            handle.remove()

    results=[]; histories=[]; reliab=[]; risk=[]
    for name in args.models:
        m=make_model(name)
        opt=torch.optim.AdamW(m.parameters(),lr=args.lr)
        criterion=nn.CrossEntropyLoss()
        best_loss=float("inf"); best=out/f"{name}.pt"
        for epoch in range(args.epochs):
            m.train();total=0.;n=0
            for x,y in loader("train",shuffle=True,epoch=epoch):
                x,y=x.to(device),y.to(device);opt.zero_grad()
                loss=criterion(m(x),y);loss.backward();opt.step()
                total+=float(loss.item())*len(y);n+=len(y)
            z,y=predict(m,loader("val"))
            val_loss=criterion(z,y).item()
            histories.append(dict(model=name,epoch=epoch+1,train_loss=total/n,val_loss=val_loss))
            print(name,epoch+1,"val loss",round(val_loss,4),flush=True)
            if val_loss<best_loss:
                best_loss=val_loss;torch.save(m.state_dict(),best)
        m.load_state_dict(torch.load(best,map_location=device,weights_only=True))
        z,y=predict(m,loader("val"));t=calibrate(z,y)
        (out/f"{name}_temperature.json").write_text(json.dumps({"temperature":t}))
        for c in CONDITIONS:
            z,y=predict(m,loader("test",c));y=y.numpy()
            for variant,temp in [("raw",1.),("calibrated",t)]:
                p=(z/temp).softmax(1)[:,1].numpy()
                results.append(dict(model=name,condition=c,variant=variant,temperature=temp,**score(y,p)))
                for conf,acc,n in calibration(y,p)[1]:
                    reliab.append(dict(model=name,condition=c,variant=variant,confidence=conf,accuracy=acc,n=n))
                conf=np.maximum(p,1-p)
                order=np.argsort(-conf, kind="stable")
                errors=((p>=.5)!=y)[order]
                for coverage in (.2,.4,.6,.8,1.):
                    k=max(1,int(np.ceil(coverage*len(y))))
                    risk.append(dict(model=name,condition=c,variant=variant,coverage=k/len(y),risk=errors[:k].mean()))
        save_cam(m,name,"clean")
    df=pd.DataFrame(results);df.to_csv(out/"metrics.csv",index=False)
    pd.DataFrame(histories).to_csv(out/"training_history.csv",index=False)
    rd=pd.DataFrame(reliab);rd.to_csv(out/"reliability.csv",index=False)
    pd.DataFrame(risk).to_csv(out/"risk_coverage.csv",index=False)
    for metric in ("macro_f1","ece"):
        pivot=df[df.variant=="calibrated"].pivot(index="condition",columns="model",values=metric).reindex(CONDITIONS)
        ax=pivot.plot.bar(figsize=(9,4),rot=15);ax.set_ylabel(metric);ax.figure.tight_layout()
        ax.figure.savefig(out/f"{metric}_by_condition.png",dpi=160);plt.close(ax.figure)
    fig,ax=plt.subplots()
    ax.plot([0,1],[0,1],"--",label="ideal")
    for (model,variant),group in rd[rd.condition=="clean"].groupby(["model","variant"]):
        ax.plot(group.confidence,group.accuracy,"o-",label=f"{model} {variant}")
    ax.set(xlim=(0,1),ylim=(0,1),xlabel="Mean confidence",ylabel="Accuracy");ax.legend()
    fig.tight_layout();fig.savefig(out/"reliability_clean.png",dpi=160);plt.close(fig)
    (out/"config.json").write_text(json.dumps(vars(args),indent=2))
    print(df.to_string(index=False))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--data",default="data");p.add_argument("--output",default="results")
    p.add_argument("--models",nargs="+",choices=["resnet50","efficientnet_b0"],default=["resnet50","efficientnet_b0"])
    p.add_argument("--epochs",type=int,default=5);p.add_argument("--batch-size",type=int,default=32)
    p.add_argument("--image-size",type=int,default=128);p.add_argument("--lr",type=float,default=1e-4)
    p.add_argument("--seed",type=int,default=42);p.add_argument("--no-pretrained",dest="pretrained",action="store_false")
    p.add_argument("--self-test",action="store_true");a=p.parse_args()
    if a.self_test:self_test()
    else:
        if min(a.epochs,a.batch_size,a.image_size)<1:p.error("epochs, batch-size, image-size must be positive")
        run(a)

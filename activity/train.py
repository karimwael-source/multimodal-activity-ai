"""Fit only on training recordings; stop/select using validation, freeze before test."""
import os
for _key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ.setdefault(_key,'4')
import argparse
import copy
import json
import platform
import random
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from .data import assert_groups
from .learning import fit_preprocessing,transform_preprocessing,FusionNet
from .metrics import summarize

ROOT=Path(__file__).resolve().parents[1]
BRANCHES={'neural_video':(0,),'neural_audio':(1,),'neural_text':(2,),
    'neural_fusion':(0,1,2),'no_video':(1,2),'no_audio':(0,2),'no_text':(0,1)}

def set_seed(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.set_num_threads(4)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True

def fit_network(arrays,y,tr,va,branches,seed,epochs=250):
    set_seed(seed);dims=[a.shape[1] for a in arrays];model=FusionNet(dims,branches,len(np.unique(y)))
    # Small tabular networks run on CPU; the expensive frozen visual encoder uses CUDA.
    x=[torch.from_numpy(a) for a in arrays];target=torch.from_numpy(y).long()
    w=len(tr)/(len(np.unique(y))*np.bincount(y[tr],minlength=len(np.unique(y))))
    lossfn=torch.nn.CrossEntropyLoss(weight=torch.tensor(w,dtype=torch.float32))
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    history=[];best=np.inf;stale=0;state=None;epoch_best=0
    for epoch in range(1,epochs+1):
        model.train();losses=[]
        order=np.random.permutation(tr)
        for k in range(0,len(order),16):
            ix=order[k:k+16];opt.zero_grad();out=model([a[ix] for a in x]);loss=lossfn(out,target[ix]);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5);opt.step();losses.append(float(loss.detach()))
        model.eval()
        with torch.no_grad():
            valout=model([a[va] for a in x]);vl=float(torch.nn.functional.cross_entropy(valout,target[va]));p=valout.softmax(1).numpy()
        m=summarize(y[va],p,len(np.unique(y)));history.append(dict(epoch=epoch,train_loss=float(np.mean(losses)),validation_loss=vl,validation_macro_f1=m['macro_f1']))
        if vl<best-1e-5:best=vl;state=copy.deepcopy(model.state_dict());epoch_best=epoch;stale=0
        else:stale+=1
        if stale>=35:break
    model.load_state_dict(state);model.eval()
    with torch.no_grad():prob=model(x).softmax(1).numpy()
    return model,prob,history,epoch_best

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--seed',type=int,default=42);args=parser.parse_args()
    set_seed(args.seed);out=ROOT/f'results/seed_{args.seed}';models=ROOT/f'models/seed_{args.seed}'
    out.mkdir(parents=True,exist_ok=True);models.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(ROOT/'data/processed/manifest.csv');z=np.load(ROOT/'data/processed/features.npz');assert_groups(df)
    if not np.array_equal(df.id.to_numpy(str),z['ids']):raise AssertionError('Manifest/cache ordering mismatch')
    y=df.label.to_numpy();tr=np.flatnonzero(df.split=='train');va=np.flatnonzero(df.split=='validation');classes=sorted(df.task.unique())
    if not np.array_equal(y,z['labels']):raise AssertionError('Cached label mismatch')
    prep=fit_preprocessing(z['video'],z['audio'],df.transcript.tolist(),tr);joblib.dump(prep,models/'preprocessing.joblib')
    arrays=transform_preprocessing(prep,z['video'],z['audio'],df.transcript.tolist());selection={};start=time.time()
    config=dict(seed=args.seed,classes=classes,epochs=250,patience=35,batch_size=16,learning_rate=.001,weight_decay=.01,
        dropout=.35,branch_width=64,head_width=64,branch_layer_normalization=True,split_seed=42,cnn_frozen=True,
        selection='Highest validation macro-F1, then lowest validation log loss; no test use',
        python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,sklearn=sklearn.__version__,feature_dimensions=[a.shape[1] for a in arrays],
        weighting='Training inverse class frequencies',neural_device='cpu',
        probabilities='Softmax/logistic probabilities, not separately calibrated; calibration not claimed')
    (out/'config.json').write_text(json.dumps(config,indent=2))
    specs={'logistic_video':(0,),'logistic_audio':(1,),'logistic_text':(2,),'logistic_fusion':(0,1,2)} if args.seed==42 else {}
    names=list(specs)+list(BRANCHES) if args.seed==42 else ['neural_fusion']
    for name in names:
        begin=time.time()
        if name in specs:
            branches=specs[name];a=np.concatenate([arrays[i] for i in branches],axis=1)
            model=LogisticRegression(C=1,class_weight='balanced',max_iter=3000,random_state=args.seed)
            model.fit(a[tr],y[tr]);prob=model.predict_proba(a)
            joblib.dump(dict(model=model,branches=branches),models/f'{name}.joblib');extra={}
        else:
            branches=BRANCHES[name];model,prob,history,best_epoch=fit_network(arrays,y,tr,va,branches,args.seed)
            torch.save(dict(state_dict=model.state_dict(),dimensions=[a.shape[1] for a in arrays],branches=branches,classes=len(classes)),models/f'{name}.pt')
            pd.DataFrame(history).to_csv(out/f'{name}_history.csv',index=False)
            extra=dict(best_epoch=best_epoch,parameters=sum(p.numel() for p in model.parameters()))
        m=summarize(y[va],prob[va],len(classes));selection[name]=dict(validation_macro_f1=m['macro_f1'],validation_accuracy=m['accuracy'],validation_log_loss=m['log_loss'],seconds=time.time()-begin,**extra)
        pred=df[['id','source_group','task','label','split']].copy();pred['predicted_label']=prob.argmax(1)
        for i,c in enumerate(classes):pred[f'p_{c}']=prob[:,i]
        pred.to_csv(out/f'{name}_predictions.csv',index=False)
        print(name,selection[name],flush=True)
    key=lambda n:(selection[n]['validation_macro_f1'],-selection[n]['validation_log_loss'])
    best=max(selection,key=key);unis=[n for n in selection if n in ['logistic_video','logistic_audio','logistic_text','neural_video','neural_audio','neural_text']]
    (out/'selection.json').write_text(json.dumps(dict(selected_model=best,best_unimodal=max(unis,key=key) if unis else None,
        fusion_model='neural_fusion',models=selection,total_seconds=time.time()-start),indent=2))
    print('Frozen selection:',best,flush=True)

if __name__=='__main__':main()

"""Independently restore all checkpoints, recompute test metrics and check contracts."""
import hashlib
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
import torch
from activity.data import assert_groups
from activity.predict import predict_cached
from sklearn.metrics import accuracy_score,f1_score,precision_score,recall_score,roc_auc_score

def main():
    torch.set_num_threads(4);df=pd.read_csv(ROOT/'data/processed/manifest.csv');z=np.load(ROOT/'data/processed/features.npz');assert_groups(df)
    assert np.array_equal(df.id.to_numpy(str),z['ids']);assert np.isfinite(z['video']).all();assert np.isfinite(z['audio']).all()
    reports=[]
    for seed in [42,43,44]:
        folder=ROOT/f'results/seed_{seed}';models=ROOT/f'models/seed_{seed}'
        classes=json.loads((folder/'config.json').read_text())['classes']
        for path in sorted(folder.glob('*_predictions.csv')):
            name=path.name.removesuffix('_predictions.csv');saved=pd.read_csv(path)
            assert np.array_equal(saved.id,df.id);assert np.array_equal(saved.label,df.label);assert np.array_equal(saved.split,df.split)
            p=predict_cached(models,name,z['video'],z['audio'],df.transcript.tolist());expected=saved[[f'p_{c}' for c in classes]].to_numpy()
            delta=float(np.max(np.abs(p-expected)));assert delta<2e-6,(seed,name,delta)
            assert np.allclose(p.sum(1),1,atol=1e-6) and (p>=0).all() and (p<=1).all()
            te=df.split=='test';y=df.loc[te,'label'];pred=p[te].argmax(1)
            metrics=dict(accuracy=float(accuracy_score(y,pred)),macro_f1=float(f1_score(y,pred,average='macro')),macro_precision=float(precision_score(y,pred,average='macro',zero_division=0)),macro_recall=float(recall_score(y,pred,average='macro')),macro_ovr_auc=float(roc_auc_score(y,p[te],multi_class='ovr',average='macro')))
            if seed==42:
                row=pd.read_csv(folder/'metrics.csv').set_index('model').loc[name]
                for k,v in metrics.items():assert abs(row[k]-v)<2e-6,(name,k,row[k],v)
            reports.append(dict(seed=seed,model=name,max_probability_difference=delta,metrics=metrics))
    sources=df.groupby('source_group').split.nunique();assert sources.max()==1
    proof=dict(status='PASS',samples=len(df),source_groups=int(df.source_group.nunique()),model_checks=len(reports),
        duplicate_video_hashes=int(df.video_sha256.duplicated().sum()),checkpoint_results=reports,
        manifest_sha256=hashlib.sha256((ROOT/'data/processed/manifest.csv').read_bytes()).hexdigest(),
        feature_cache_sha256=hashlib.sha256((ROOT/'data/processed/features.npz').read_bytes()).hexdigest())
    (ROOT/'results/seed_42/verification.json').write_text(json.dumps(proof,indent=2));print(json.dumps(proof,indent=2))

if __name__=='__main__':main()

"""Restore saved preprocessing/classifier and predict from cached real recordings."""
from pathlib import Path
import joblib
import numpy as np
import torch
from .learning import FusionNet,transform_preprocessing

def predict_cached(model_dir,name,video,audio,text):
    model_dir=Path(model_dir);prep=joblib.load(model_dir/'preprocessing.joblib');x=transform_preprocessing(prep,video,audio,text)
    path=model_dir/f'{name}.pt'
    if path.exists():
        checkpoint=torch.load(path,map_location='cpu',weights_only=True)
        model=FusionNet(checkpoint['dimensions'],checkpoint['branches'],checkpoint['classes']);model.load_state_dict(checkpoint['state_dict']);model.eval()
        with torch.no_grad():return model([torch.from_numpy(a) for a in x]).softmax(1).numpy()
    item=joblib.load(model_dir/f'{name}.joblib')
    return item['model'].predict_proba(np.concatenate([x[i] for i in item['branches']],axis=1))

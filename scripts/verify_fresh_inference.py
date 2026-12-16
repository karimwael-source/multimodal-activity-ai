"""Decode one held-out source anew and compare against stored features and predictions."""
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from predict_new import predict_recording

def main():
    df=pd.read_csv(ROOT/'data/processed/manifest.csv');i=int(df.index[df.split=='test'][0]);r=df.iloc[i];z=np.load(ROOT/'data/processed/features.npz')
    p,v,a,text,info=predict_recording(ROOT/r.video_path,ROOT/r.subtitle_path)
    saved=pd.read_csv(ROOT/'results/seed_42/neural_fusion_predictions.csv');classes=json.loads((ROOT/'results/seed_42/config.json').read_text())['classes']
    expected=saved.loc[i,[f'p_{c}' for c in classes]].to_numpy(float)
    diffs=dict(video_features=float(np.max(abs(v-z['video'][i]))),audio_features=float(np.max(abs(a-z['audio'][i]))),probabilities=float(np.max(abs(p-expected))))
    assert text==r.transcript;assert diffs['video_features']<1e-5;assert diffs['audio_features']<1e-5;assert diffs['probabilities']<2e-6
    result=dict(status='PASS',id=r.id,split=r.split,observed=r.task,predicted=classes[int(p.argmax())],maximum_absolute_differences=diffs,video_seconds=info['video_seconds'])
    (ROOT/'results/seed_42/fresh_inference_verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

if __name__=='__main__':main()

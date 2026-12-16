"""Predict from a real video plus its speech SRT, or replay a packaged feature record."""
import argparse
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
import torch
from activity.predict import predict_cached

def predict_recording(video,subtitle,model='neural_fusion',seed=42):
    from activity.features import visual_features,audio_from_video,audio_descriptor,parse_srt,resnet18,ResNet18_Weights
    torch.set_num_threads(4);device='cuda' if torch.cuda.is_available() else 'cpu'
    w=ResNet18_Weights.IMAGENET1K_V1;encoder=resnet18(weights=w);encoder.fc=torch.nn.Identity();encoder.eval().to(device)
    for parameter in encoder.parameters():parameter.requires_grad_(False)
    v,info,_=visual_features(video,encoder,w.transforms(),device);y,warnings=audio_from_video(video);a=audio_descriptor(y)
    cues=parse_srt(Path(subtitle).read_text(encoding='utf-8-sig',errors='replace'))
    text=' '.join(c[2] for c in cues if c[1]>0 and c[0]<info['video_seconds'])
    if len(text.split())<20:raise ValueError('A matching real speech transcript with at least 20 words is required')
    if abs(len(y)/16000-info['video_seconds'])>max(3,.03*info['video_seconds']):raise ValueError('Audio/video duration mismatch')
    p=predict_cached(ROOT/f'models/seed_{seed}',model,v[None],a[None],[text])[0]
    return p,v,a,text,info

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--video',type=Path);parser.add_argument('--transcript-srt',type=Path)
    parser.add_argument('--cached-id');parser.add_argument('--model',default='neural_fusion');parser.add_argument('--seed',type=int,default=42);parser.add_argument('--output',type=Path)
    args=parser.parse_args();torch.set_num_threads(4)
    classes=json.loads((ROOT/f'results/seed_{args.seed}/config.json').read_text())['classes']
    if args.cached_id:
        if args.video or args.transcript_srt:parser.error('Use either a cached ID or new media paths')
        df=pd.read_csv(ROOT/'data/processed/manifest.csv');z=np.load(ROOT/'data/processed/features.npz');indices=np.flatnonzero(df.id==args.cached_id)
        if len(indices)!=1:raise ValueError('Unknown or duplicated cached ID')
        i=int(indices[0]);p=predict_cached(ROOT/f'models/seed_{args.seed}',args.model,z['video'][i:i+1],z['audio'][i:i+1],[df.iloc[i].transcript])[0]
        origin=dict(mode='cached feature replay',id=args.cached_id,observed_task=df.iloc[i].task)
    else:
        if args.video is None or args.transcript_srt is None:parser.error('Provide --video and --transcript-srt, or --cached-id')
        p,_,_,_,info=predict_recording(args.video,args.transcript_srt,args.model,args.seed);origin=dict(mode='fresh media inference',video=str(args.video),video_seconds=info['video_seconds'])
    result=dict(**origin,model=args.model,predicted_activity=classes[int(p.argmax())],probabilities={c:float(p[i]) for i,c in enumerate(classes)},
        probability_note='Model probabilities are not separately calibrated; educational five-class recognition only.')
    content=json.dumps(result,indent=2);print(content)
    if args.output:args.output.write_text(content)

if __name__=='__main__':main()

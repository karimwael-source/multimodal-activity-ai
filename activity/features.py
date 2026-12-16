"""Extract genuine appearance/motion and audio descriptors from matching recordings."""
import os
for _key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS']:os.environ.setdefault(_key,'4')
import hashlib
import argparse
import json
import re
import shutil
import subprocess
import time
from pathlib import Path
import cv2
import librosa
import numpy as np
import pandas as pd
import torch
import torchvision
from PIL import Image
from torchvision.models import resnet18,ResNet18_Weights
from .data import parse_srt,grouped_split,assert_groups,canonical_groups,shift_srt

ROOT=Path(__file__).resolve().parents[1]
cv2.setNumThreads(4)
torch.set_num_threads(4)
EXTRACTOR_SIGNATURE='niv-v1-resnet18-imagenet1k-v1-32anchors-farneback112-mfcc40-delta40-spectral7-fft1024-hop512-mel64|'+cv2.__version__+'|'+torch.__version__+'|'+torchvision.__version__+'|'+librosa.__version__

def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def flow_descriptor(a,b):
    flow=cv2.calcOpticalFlowFarneback(a,b,None,.5,3,15,3,5,1.2,0)
    mag,ang=cv2.cartToPolar(flow[...,0],flow[...,1])
    hist=np.histogram(ang,bins=np.linspace(0,2*np.pi,9),weights=mag)[0]
    hist=hist/max(float(hist.sum()),1e-8)
    return np.r_[mag.mean(),mag.std(),np.quantile(mag,[.5,.9,.99]),(mag>.5).mean(),hist].astype(np.float32)

def audio_descriptor(y,sr=16000):
    if len(y)<sr or not np.isfinite(y).all() or np.sqrt(np.mean(y*y))<1e-5:raise ValueError('Missing, too-short, nonfinite or silent audio')
    spec=np.abs(librosa.stft(y,n_fft=1024,hop_length=512))
    mel=librosa.feature.melspectrogram(S=spec**2,sr=sr,n_mels=64,n_fft=1024)
    mfcc=librosa.feature.mfcc(S=librosa.power_to_db(mel),n_mfcc=40)
    delta=librosa.feature.delta(mfcc)
    prob=spec/(spec.sum(axis=0,keepdims=True)+1e-10)
    entropy=-(prob*np.log(prob+1e-10)).sum(axis=0,keepdims=True)
    spectral=np.concatenate([
        librosa.feature.spectral_centroid(S=spec,sr=sr),
        librosa.feature.spectral_bandwidth(S=spec,sr=sr),
        librosa.feature.spectral_rolloff(S=spec,sr=sr),
        librosa.feature.spectral_flatness(S=spec),
        librosa.feature.zero_crossing_rate(y,frame_length=1024,hop_length=512),
        librosa.feature.rms(S=spec,frame_length=1024,hop_length=512),entropy],axis=0)
    allf=np.concatenate([mfcc,delta,spectral],axis=0)
    return np.r_[allf.mean(axis=1),allf.std(axis=1)].astype(np.float32)

def audio_from_video(path):
    ffmpeg=shutil.which('ffmpeg')
    if not ffmpeg:raise RuntimeError('FFmpeg is required on PATH')
    p=subprocess.run([ffmpeg,'-v','error','-threads','2','-i',str(path),'-vn','-ac','1','-ar','16000','-f','f32le','pipe:1'],capture_output=True,timeout=180)
    if p.returncode:raise ValueError('Audio decode failed: '+p.stderr.decode(errors='replace')[:300])
    y=np.frombuffer(p.stdout,dtype='<f4').copy()
    return y,p.stderr.decode(errors='replace')

def visual_features(path,encoder,transform,device,n_samples=32):
    cap=cv2.VideoCapture(str(path))
    count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));fps=float(cap.get(cv2.CAP_PROP_FPS))
    if not cap.isOpened() or count<40 or fps<=0:raise ValueError('Invalid video duration/FPS')
    # Adjacent-frame pairs, distributed over the entire clip; no flow across distant scenes.
    positions=np.unique(np.linspace(0,count-2,n_samples).astype(int));wanted=set(positions)|set(positions+1)
    selected={}
    for i in range(count):
        if i in wanted:
            ok,frame=cap.read()
            if not ok:break
            selected[i]=frame
        elif not cap.grab():break
    cap.release()
    anchors=[int(i) for i in positions if i in selected and i+1 in selected]
    if len(anchors)<16:raise ValueError(f'Too few decoded temporal samples: {len(anchors)}')
    tensors=[transform(Image.fromarray(cv2.cvtColor(selected[i],cv2.COLOR_BGR2RGB))) for i in anchors]
    deep=[]
    with torch.no_grad():
        for k in range(0,len(tensors),16):deep.append(encoder(torch.stack(tensors[k:k+16]).to(device)).cpu().numpy())
    deep=np.concatenate(deep)
    flows=[]
    for i in anchors:
        a=cv2.resize(cv2.cvtColor(selected[i],cv2.COLOR_BGR2GRAY),(112,112))
        b=cv2.resize(cv2.cvtColor(selected[i+1],cv2.COLOR_BGR2GRAY),(112,112))
        flows.append(flow_descriptor(a,b))
    flows=np.stack(flows)
    middle=selected[anchors[len(anchors)//2]]
    return np.r_[deep.mean(0),deep.std(0),flows.mean(0),flows.std(0)].astype(np.float32),dict(
        decoded_samples=len(anchors),fps=fps,frame_count=count,video_seconds=count/fps,
        motion_mean=float(flows[:,0].mean())),middle

def metadata_lookup(raw):
    result={}
    # Publisher corrections override metadata within the archive.
    files=list(raw.rglob('*.txt'))+list((ROOT/'data/source').glob('*.txt'))
    for path in files:
        for line in path.read_text(errors='replace').splitlines():
            bits=line.split('\t')
            if len(bits)>=7 and 'youtube.com' in bits[0]:
                try:
                    url,identifier=bits[:2];a,b,dur=map(lambda s:float(s.replace(' ','')),bits[2:5])
                    result[identifier]=dict(original_url=url,source_group=url.split('v=')[-1].split('&')[0],
                        source_start_seconds=a,source_end_seconds=b,source_duration_seconds=dur,
                        metadata_frames=int(bits[5]),metadata_fps=float(bits[6]))
                except ValueError:raise ValueError(f'Malformed video metadata: {path}: {line}')
    return result

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--cache-only',action='store_true',help='Only prefill completed recordings; never emit a partial dataset or experimental results.');args=parser.parse_args()
    output=ROOT/'data/processed';cache=output/'cache';thumbs=output/'thumbnails'
    for p in [output,cache,thumbs]:p.mkdir(parents=True,exist_ok=True)
    raw=ROOT/'data/raw/data_release';meta=metadata_lookup(raw)
    videos=sorted(raw.rglob('*.mpg'))
    tasks=sorted({p.parent.parent.name for p in videos})
    if len(tasks)!=5 and not args.cache_only:raise ValueError(f'Expected 5 tasks: {tasks}')
    expected={f'{task}_{i:04d}' for task in tasks for i in range(1,31)}
    present={p.stem for p in videos}
    if present-expected:raise ValueError('Unexpected source IDs: '+str(present-expected))
    if not args.cache_only and not (expected-{'repot_0026'}).issubset(present):
        raise ValueError('Incomplete extraction of the verified 149-recording publisher archive; re-extract instead of silently shrinking the cohort.')
    device='cuda' if torch.cuda.is_available() else 'cpu'
    weights=ResNet18_Weights.IMAGENET1K_V1;encoder=resnet18(weights=weights);encoder.fc=torch.nn.Identity();encoder.eval().to(device)
    for p in encoder.parameters():p.requires_grad_(False)
    transform=weights.transforms();records=[];exclusions=[];vfeatures=[];afeatures=[];start=time.time()
    if not args.cache_only:
        for identifier in sorted(expected-present):
            exclusions.append(dict(id=identifier,task=identifier.rsplit('_',1)[0],reason='Absent from the official corrected archive; no synthetic substitute or alternative source used.'))
    for i,path in enumerate(videos):
        identifier=path.stem;task=path.parent.parent.name
        try:
            if identifier not in meta:raise ValueError('No source URL/offset metadata')
            sub=path.parent.parent/'subtitles/manual'/f'{identifier}.srt'
            if task=='cpr':sub=ROOT/'data/errata/cpr/manual'/f'{identifier}.srt'
            if not sub.exists():raise ValueError('No matching real manual speech subtitles')
            original_sub=sub;offset=0.
            # Audit finding: this one manual file retains original-video timestamps.
            # First cue 82.09s; publisher clip begins at original 80s and lasts 440s.
            if identifier=='changing_tire_0020':
                offset=meta[identifier]['source_start_seconds']
                sub=output/'corrected_subtitles'/f'{identifier}.srt';sub.parent.mkdir(exist_ok=True)
                sub.write_text(shift_srt(original_sub.read_text(encoding='utf-8-sig',errors='replace'),offset),encoding='utf-8')
            cue=parse_srt(sub.read_text(encoding='utf-8-sig',errors='replace'))
            if not cue:raise ValueError('Unparseable speech subtitles')
            npz=cache/f'{identifier}.npz';infofile=cache/f'{identifier}.json'
            video_sha=digest(path);subtitle_sha=digest(sub)
            cached=json.loads(infofile.read_text()) if infofile.exists() else {}
            fresh=cached.get('video_sha256')==video_sha and cached.get('subtitle_sha256')==subtitle_sha and cached.get('extractor_signature')==EXTRACTOR_SIGNATURE
            if npz.exists() and infofile.exists() and fresh:
                z=np.load(npz);v,a=z['video'],z['audio'];info=json.loads(infofile.read_text())
            else:
                v,info,middle=visual_features(path,encoder,transform,device)
                y,warnings=audio_from_video(path);a=audio_descriptor(y)
                info.update(audio_seconds=len(y)/16000,audio_rms=float(np.sqrt(np.mean(y*y))),decode_warnings=warnings,
                    video_sha256=video_sha,subtitle_sha256=subtitle_sha,extractor_signature=EXTRACTOR_SIGNATURE)
                np.savez_compressed(npz,video=v,audio=a);infofile.write_text(json.dumps(info,indent=2))
                cv2.imwrite(str(thumbs/f'{identifier}.jpg'),middle)
            duration=info['video_seconds']
            # Original release subtitles are already clip-relative; do not subtract source offset again.
            valid_cues=[c for c in cue if c[1]>0 and c[0]<duration]
            if len(valid_cues)<2:raise ValueError('No usable clip-aligned speech')
            text=' '.join(c[2] for c in valid_cues)
            if len(text.split())<20:raise ValueError('Less than 20 speech words')
            if abs(info['audio_seconds']-duration)>max(3,.03*duration):raise ValueError('Audio/video duration mismatch')
            if not np.isfinite(v).all() or not np.isfinite(a).all():raise ValueError('Nonfinite features')
            rec=dict(id=identifier,task=task,label=tasks.index(task),**meta[identifier],
                video_path=str(path.relative_to(ROOT)),subtitle_path=str(sub.relative_to(ROOT)),
                original_subtitle_path=str(original_sub.relative_to(ROOT)),subtitle_offset_correction_seconds=offset,
                transcript=text,transcript_words=len(text.split()),subtitle_cues=len(valid_cues),
                subtitle_outside_clip=len(cue)-len(valid_cues),subtitle_last_end=cue[-1][1],
                metadata_duration_difference_seconds=duration-meta[identifier]['source_duration_seconds'],**info)
            records.append(rec);vfeatures.append(v);afeatures.append(a)
            print(f'{i+1}/150 {identifier} OK {duration:.1f}s {len(text.split())} words',flush=True)
        except (ValueError,FileNotFoundError,subprocess.TimeoutExpired) as e:
            exclusions.append(dict(id=identifier,task=task,reason=str(e)));print('EXCLUDE',identifier,str(e),flush=True)
    if args.cache_only:print('Cache prefill complete; no partial manifest or results emitted.',flush=True);return
    if len(records)<100:raise ValueError('Fewer than 100 valid videos; inspect modalities instead of silently shrinking cohort')
    if len(records)+len(exclusions)!=len(expected):raise AssertionError('Source cohort accounting mismatch')
    df=pd.DataFrame(records);df['original_source_id']=df.source_group;df['source_group']=canonical_groups(df);df['split']=grouped_split(df,42);assert_groups(df)
    df.to_csv(output/'manifest.csv',index=False)
    np.savez_compressed(output/'features.npz',video=np.stack(vfeatures),audio=np.stack(afeatures),ids=df.id.to_numpy(str),labels=df.label.to_numpy(),split=df.split.to_numpy(str))
    pd.DataFrame(exclusions,columns=['id','task','reason']).to_csv(output/'exclusions.csv',index=False)
    (output/'extraction.json').write_text(json.dumps(dict(classes=tasks,advertised_source_videos=len(expected),source_videos=len(videos),retained=len(df),excluded=exclusions,
        feature_shapes={'video':list(np.stack(vfeatures).shape),'audio':list(np.stack(afeatures).shape)},
        cnn='torchvision ResNet18 IMAGENET1K_V1, frozen, global pooled 512 values, temporal mean+std',
        optical_flow='Farneback on adjacent frames at 32 uniformly spaced anchors; 14 descriptors mean+std (28). Resolution 112x112.',
        audio='Original soundtrack to mono 16kHz; 40 MFCC+40 deltas+7 spectral descriptors, mean+std=174; FFT1024 hop512 mel64.',
        text='Matching manual speech subtitles; corrected CPR erratum. No metadata labels/names appended.',
        local_subtitle_correction='changing_tire_0020 manual SRT retained original-clock timestamps: subtract publisher source-start offset 80s; preserve original and corrected sidecar.',
        duration_tolerance='Audio/video duration difference <=max(3s,3% of video duration). changing_tire_0012 source video is about6.5s longer than its audio; original streams retained.',
        device=device,seconds=time.time()-start,seed=42,speaker_independence=False,
        versions=dict(torch=torch.__version__,torchvision=torchvision.__version__,opencv=cv2.__version__,librosa=librosa.__version__,numpy=np.__version__),
        ffmpeg=shutil.which('ffmpeg')),indent=2))
    print(df.groupby(['split','task']).size().to_string(),flush=True)

if __name__=='__main__':main()

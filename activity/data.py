"""Alignment and source-group contracts, independent of model outcomes."""
import html
import re
from pathlib import PurePosixPath
import numpy as np
from sklearn.model_selection import train_test_split

CLASSES=['changing_tire','coffee','cpr','jump_car','repot']

def safe_member(name):
    p=PurePosixPath(name)
    return not p.is_absolute() and '..' not in p.parts and ':' not in name and '\\' not in name

def parse_srt(text):
    cues=[]
    pat=r'(\d{2}):(\d{2}):(\d{2})[,.](\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2})[,.](\d{3})[^\n]*\n(.*?)(?=\n\s*\n|\Z)'
    for m in re.finditer(pat,text.replace('\r',''),re.S):
        a=list(map(int,m.groups()[:8]));start=a[0]*3600+a[1]*60+a[2]+a[3]/1000;end=a[4]*3600+a[5]*60+a[6]+a[7]/1000
        speech=html.unescape(re.sub('<[^>]*>','',m.group(9)))
        speech=re.sub(r'\s+',' ',speech).strip()
        if end>start and speech:cues.append((start,end,speech))
    return cues

def shift_srt(text,offset):
    """Rebase a source-clock subtitle file without inventing or paraphrasing speech."""
    def stamp(seconds):
        ms=max(0,round(seconds*1000));h,ms=divmod(ms,3600000);m,ms=divmod(ms,60000);s,ms=divmod(ms,1000)
        return f'{h:02d}:{m:02d}:{s:02d},{ms:03d}'
    output=[]
    for a,b,speech in parse_srt(text):
        if b<=offset:continue
        output.append(f'{len(output)+1}\n{stamp(a-offset)} --> {stamp(b-offset)}\n{speech}\n')
    return '\n'.join(output)

def grouped_split(df,seed=42):
    if (df.groupby('source_group').label.nunique()>1).any():raise ValueError('A source spans different labels; inspect it before splitting.')
    groups=df[['source_group','label']].drop_duplicates()
    trva,te=train_test_split(groups,test_size=.2,stratify=groups.label,random_state=seed)
    tr,va=train_test_split(trva,test_size=.25,stratify=trva.label,random_state=seed)
    lookup={g:s for s,d in [('train',tr),('validation',va),('test',te)] for g in d.source_group}
    return df.source_group.map(lookup).to_numpy()

def canonical_groups(df):
    """Union source IDs and identical recording bytes before assigning splits."""
    parent={s:s for s in df.source_group}
    def find(x):
        while parent[x]!=x:parent[x]=parent[parent[x]];x=parent[x]
        return x
    for _,part in df.groupby('video_sha256'):
        if part.label.nunique()>1:raise ValueError('Identical media assigned conflicting activity labels')
        ids=sorted(part.source_group.unique());root=find(ids[0])
        for s in ids[1:]:parent[find(s)]=root
    return np.array([find(s) for s in df.source_group])

def assert_groups(df):
    if df.id.duplicated().any():raise AssertionError('Duplicate sample IDs')
    if (df.groupby('source_group').split.nunique()>1).any():raise AssertionError('Source video leaks across splits')
    if 'video_sha256' in df and (df.groupby('video_sha256').split.nunique()>1).any():raise AssertionError('Identical video bytes leak across splits')
    if set(df.split)!={'train','validation','test'}:raise AssertionError('Missing split')
    for s in df.split.unique():
        if set(df[df.split==s].label)!=set(df.label):raise AssertionError('Class missing from a split')

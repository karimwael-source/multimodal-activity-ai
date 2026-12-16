"""Acquire official NIV media and subtitle erratum; never silently relabel media MIT."""
import hashlib
import json
import sys
import tarfile
import time
from pathlib import Path
import requests
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from activity.data import safe_member
BASE='https://www.di.ens.fr/willow/research/instructionvideos/'

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def download(url,path):
    if path.exists():return
    tmp=path.with_suffix(path.suffix+'.partial');n=0;last=time.time()
    with requests.get(url,stream=True,timeout=(30,120)) as r:
        r.raise_for_status()
        with open(tmp,'wb') as f:
            for b in r.iter_content(1024*1024):
                f.write(b);n+=len(b)
                if time.time()-last>20:print(f'{path.name}: {n/1024**2:.0f} MiB',flush=True);last=time.time()
    tmp.replace(path)

def unpack(path,dest):
    dest.mkdir(parents=True,exist_ok=True)
    with tarfile.open(path) as t:
        for m in t:
            if not safe_member(m.name) or m.issym() or m.islnk():raise ValueError('Unsafe archive entry '+m.name)
            if m.isfile() or m.isdir():t.extract(m,dest)

def main():
    source=ROOT/'data/source';source.mkdir(parents=True,exist_ok=True)
    items=[]
    for name in ['data_new.tar.gz','manual_cpr.tar.gz','changing_tire.txt','coffee.txt']:
        path=source/name;download(BASE+name,path)
        items.append(dict(url=BASE+name,file=str(path.relative_to(ROOT)),bytes=path.stat().st_size,sha256=sha(path)))
    marker=ROOT/'data/raw/.extracted'
    if not marker.exists():
        unpack(source/'data_new.tar.gz',ROOT/'data/raw');unpack(source/'manual_cpr.tar.gz',ROOT/'data/errata/cpr')
        marker.write_text('Original archive and CPR subtitle erratum extracted.\n')
    evidence=dict(dataset='NIV / Narrated Instruction Videos',paper='https://arxiv.org/abs/1506.09215',
        publisher_page=BASE,retrieved_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),files=items,
        license_scope='Repository code is MIT. No separate explicit raw-video redistribution license was identified on the official release page. Raw source recordings are not asserted to be MIT or public domain.',
        use='Official public research release used locally for educational analysis with attribution.',
        redistribution='Deliver source URLs, checksums, acquisition code and own experimental outputs. Raw-media public rehosting is not authorized by a verified dataset license.',
        credit='Jean-Baptiste Alayrac, Piotr Bojanowski, Nishant Agrawal, Josef Sivic, Ivan Laptev, Simon Lacoste-Julien; original video creators.',
        subtitle_erratum='Use data/errata/cpr/manual instead of the original CPR manual subtitles.',
        source_group='Original YouTube video ID. Speaker/channel independence is not established.')
    (source/'provenance.json').write_text(json.dumps(evidence,indent=2))
    print('Acquisition complete',flush=True)

if __name__=='__main__':main()

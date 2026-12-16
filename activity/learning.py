"""Training-only transforms and compact neural fusion architecture."""
import numpy as np
import torch
from torch import nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

def fit_preprocessing(video,audio,text,train):
    tfidf=TfidfVectorizer(max_features=2000,ngram_range=(1,2),min_df=1,max_df=1.,sublinear_tf=True,stop_words='english')
    tfidf.fit([text[i] for i in train])
    return dict(video_scaler=StandardScaler().fit(video[train]),audio_scaler=StandardScaler().fit(audio[train]),tfidf=tfidf)

def transform_preprocessing(prep,video,audio,text):
    return [np.clip(prep['video_scaler'].transform(video),-10,10).astype(np.float32),
        np.clip(prep['audio_scaler'].transform(audio),-10,10).astype(np.float32),
        prep['tfidf'].transform(text).toarray().astype(np.float32)]

class FusionNet(nn.Module):
    def __init__(self,dimensions,branches=(0,1,2),classes=5):
        super().__init__();self.branches=tuple(branches)
        self.projectors=nn.ModuleDict({str(i):nn.Sequential(nn.Linear(dimensions[i],64),nn.LayerNorm(64),nn.ReLU(),nn.Dropout(.35)) for i in branches})
        self.head=nn.Sequential(nn.Linear(64*len(branches),64),nn.ReLU(),nn.Dropout(.35),nn.Linear(64,classes))

    def forward(self,x):
        return self.head(torch.cat([self.projectors[str(i)](x[i]) for i in self.branches],dim=1))

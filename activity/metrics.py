"""Multiclass metrics and stratified source-recording bootstrap."""
import numpy as np
from sklearn.metrics import accuracy_score,precision_recall_fscore_support,confusion_matrix,roc_auc_score,log_loss

def summarize(y,p,n_classes=5):
    y=np.asarray(y);p=np.asarray(p,dtype=np.float64)
    totals=p.sum(axis=1,keepdims=True)
    if not np.isfinite(p).all() or (p<0).any() or not np.allclose(totals,1,atol=1e-6,rtol=0):raise ValueError('Invalid classifier probabilities')
    # CSV reload promotes float32 softmax to float64. Correct only its bounded
    # summation roundoff, so sklearn does not misinterpret it as unnormalized scores.
    p=p/totals;pred=p.argmax(1)
    precision,recall,f1,support=precision_recall_fscore_support(y,pred,labels=np.arange(n_classes),zero_division=0)
    auc=float(roc_auc_score(y,p,multi_class='ovr',average='macro',labels=np.arange(n_classes))) if len(np.unique(y))==n_classes else None
    accuracy=float(accuracy_score(y,pred));n=len(y);z=1.959963984540054
    center=(accuracy+z*z/(2*n))/(1+z*z/n);half=z*np.sqrt(accuracy*(1-accuracy)/n+z*z/(4*n*n))/(1+z*z/n)
    return dict(n=len(y),accuracy=accuracy,accuracy_wilson_low=float(center-half),accuracy_wilson_high=float(center+half),macro_precision=float(precision.mean()),
        macro_recall=float(recall.mean()),macro_f1=float(f1.mean()),macro_ovr_auc=auc,
        log_loss=float(log_loss(y,p,labels=np.arange(n_classes))),
        brier_multiclass=float(np.mean(np.sum((p-np.eye(n_classes)[y])**2,axis=1))),
        confusion_matrix=confusion_matrix(y,pred,labels=np.arange(n_classes)).tolist(),
        per_class=[dict(label=i,precision=float(precision[i]),recall=float(recall[i]),f1=float(f1[i]),support=int(support[i])) for i in range(n_classes)])

def paired_bootstrap(y,fusion,baseline,n_classes=5,n_boot=1000,seed=42,source_groups=None):
    y=np.asarray(y);rng=np.random.default_rng(seed)
    source_groups=np.arange(len(y)) if source_groups is None else np.asarray(source_groups)
    members={g:np.flatnonzero(source_groups==g) for g in np.unique(source_groups)}
    groups=[np.unique(source_groups[y==c]) for c in range(n_classes)]
    if any(len(np.unique(y[ix]))!=1 for ix in members.values()):raise ValueError('Source group spans classes')
    values={k:[] for k in ['fusion_macro_f1','baseline_macro_f1','macro_f1_difference','accuracy_difference']}
    for _ in range(n_boot):
        drawn=np.concatenate([rng.choice(g,len(g),replace=True) for g in groups])
        ix=np.concatenate([members[g] for g in drawn])
        f=precision_recall_fscore_support(y[ix],fusion[ix].argmax(1),labels=np.arange(n_classes),zero_division=0)[2].mean()
        b=precision_recall_fscore_support(y[ix],baseline[ix].argmax(1),labels=np.arange(n_classes),zero_division=0)[2].mean()
        values['fusion_macro_f1'].append(f);values['baseline_macro_f1'].append(b);values['macro_f1_difference'].append(f-b)
        values['accuracy_difference'].append(np.mean(fusion[ix].argmax(1)==y[ix])-np.mean(baseline[ix].argmax(1)==y[ix]))
    return {k:dict(low=float(np.quantile(v,.025)),high=float(np.quantile(v,.975)),replicates=n_boot) for k,v in values.items()}

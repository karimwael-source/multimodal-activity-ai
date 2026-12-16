"""Read frozen predictions, report the same held-out source recordings for every model."""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve,auc
from .metrics import summarize,paired_bootstrap

ROOT=Path(__file__).resolve().parents[1]
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':160})

def main():
    folder=ROOT/'results/seed_42';fig=folder/'figures';fig.mkdir(exist_ok=True)
    config=json.loads((folder/'config.json').read_text());selection=json.loads((folder/'selection.json').read_text());classes=config['classes']
    manifest=pd.read_csv(ROOT/'data/processed/manifest.csv');rows=[];detail={};predictions={};intervals={}
    for path in sorted(folder.glob('*_predictions.csv')):
        name=path.name.removesuffix('_predictions.csv');df=pd.read_csv(path);t=df[df.split=='test']
        if not np.array_equal(t.id,manifest.loc[manifest.split=='test','id']):raise AssertionError('Unequal evaluation cohorts')
        y=t.label.to_numpy();p=t[[f'p_{c}' for c in classes]].to_numpy();m=summarize(y,p,len(classes))
        rows.append(dict(model=name,**{k:v for k,v in m.items() if k not in ['confusion_matrix','per_class']}));detail[name]=m;predictions[name]=p
        b=paired_bootstrap(y,p,p,len(classes),1000,42,t.source_group.to_numpy())
        intervals[name]=b['fusion_macro_f1']
    metrics=pd.DataFrame(rows);metrics.to_csv(folder/'metrics.csv',index=False)
    (folder/'detailed_metrics.json').write_text(json.dumps(detail,indent=2));(folder/'bootstrap_intervals.json').write_text(json.dumps(intervals,indent=2))
    paired=paired_bootstrap(y,predictions['neural_fusion'],predictions[selection['best_unimodal']],len(classes),2000,42,t.source_group.to_numpy())
    (folder/'paired_comparison.json').write_text(json.dumps(dict(fusion='neural_fusion',baseline=selection['best_unimodal'],
        baseline_selection='Validation macro-F1 then validation log loss; frozen before test',
        method='Paired stratified source-video bootstrap; preserves the number of source groups in each class; conditional on fitted models and this split.',intervals=paired),indent=2))
    plot=metrics.sort_values('macro_f1');names=plot.model.tolist();vals=plot.macro_f1.to_numpy()
    lows=np.array([intervals[n]['low'] for n in names]);highs=np.array([intervals[n]['high'] for n in names])
    f,ax=plt.subplots(figsize=(10,6));ax.barh(names,vals,color=['#ed8936' if n=='neural_fusion' else '#187d8b' for n in names]);ax.errorbar(vals,np.arange(len(vals)),xerr=np.maximum(0,np.array([vals-lows,highs-vals])),fmt='none',ecolor='#23323c',capsize=3)
    ax.set(xlim=(0,1.04),xlabel='Macro F1; 95% source-video bootstrap interval',title='Common held-out recordings: unimodal and fusion models');f.tight_layout();f.savefig(fig/'model_comparison.png');plt.close(f)
    compare=['neural_fusion',selection['best_unimodal']];f,axes=plt.subplots(1,2,figsize=(12,5))
    labels=[c.replace('_',' ') for c in classes]
    for name,ax in zip(compare,axes):
        cm=np.array(detail[name]['confusion_matrix']);ax.imshow(cm,cmap='Blues',vmin=0,vmax=max(cm.max(),1))
        for (i,j),value in np.ndenumerate(cm):ax.text(j,i,str(value),ha='center',va='center',color='white' if value>cm.max()*.5 else '#132737')
        ax.set(xticks=np.arange(len(classes)),yticks=np.arange(len(classes)),xticklabels=labels,yticklabels=labels,title=name,xlabel='Predicted activity',ylabel='Observed activity');ax.tick_params(axis='x',rotation=35)
    f.tight_layout();f.savefig(fig/'confusion_matrices.png');plt.close(f)
    f,ax=plt.subplots(figsize=(7,5))
    for i,c in enumerate(classes):
        fp,tp,_=roc_curve(y==i,predictions['neural_fusion'][:,i]);ax.plot(fp,tp,label=f'{c.replace("_"," ")} (AUC {auc(fp,tp):.3f})')
    ax.plot([0,1],[0,1],'--',color='gray');ax.set(xlabel='False-positive rate',ylabel='True-positive rate',title='Fusion: one-versus-rest ROC on held-out recordings');ax.legend(fontsize=9);f.tight_layout();f.savefig(fig/'roc.png');plt.close(f)
    f,ax=plt.subplots(figsize=(8,4));counts=manifest.groupby(['task','split']).size().unstack(fill_value=0)[['train','validation','test']];counts.plot.bar(stacked=True,ax=ax,color=['#263b59','#187d8b','#ed8936']);ax.set(ylabel='Source recordings',xlabel='',title='Source-video split and common modality cohort');ax.tick_params(axis='x',rotation=25);f.tight_layout();f.savefig(fig/'cohort.png');plt.close(f)
    f,axes=plt.subplots(1,2,figsize=(11,4))
    for name in ['neural_video','neural_audio','neural_text','neural_fusion']:
        h=pd.read_csv(folder/f'{name}_history.csv');axes[0].plot(h.epoch,h.validation_loss,label=name);axes[1].plot(h.epoch,h.validation_macro_f1,label=name)
    axes[0].set(xlabel='Epoch',ylabel='Validation cross-entropy',title='Early stopping uses validation loss');axes[1].set(xlabel='Epoch',ylabel='Validation macro F1',title='Validation learning trajectories');axes[1].legend(fontsize=8);f.tight_layout();f.savefig(fig/'learning_curves.png');plt.close(f)
    prep=joblib.load(ROOT/'models/seed_42/preprocessing.joblib');model=joblib.load(ROOT/'models/seed_42/logistic_text.joblib')['model'];terms=prep['tfidf'].get_feature_names_out()
    words={c:[dict(term=terms[j],coefficient=float(model.coef_[i,j])) for j in np.argsort(model.coef_[i])[-10:][::-1]] for i,c in enumerate(classes)}
    (folder/'text_feature_weights.json').write_text(json.dumps(words,indent=2))
    f,axes=plt.subplots(1,len(classes),figsize=(16,4.2))
    for c,ax in zip(classes,axes):
        items=list(reversed(words[c][:7]));ax.barh([a['term'] for a in items],[a['coefficient'] for a in items],color='#187d8b');ax.set(title=c.replace('_',' '),xlabel='Logistic weight')
    f.tight_layout();f.savefig(fig/'text_features.png');plt.close(f)
    seeds=[]
    for seed in [42,43,44]:
        path=ROOT/f'results/seed_{seed}/neural_fusion_predictions.csv'
        if path.exists():
            d=pd.read_csv(path);s=d[d.split=='test'];m=summarize(s.label,s[[f'p_{c}' for c in classes]].to_numpy(),len(classes));seeds.append(dict(seed=seed,**{k:m[k] for k in ['accuracy','macro_f1','macro_ovr_auc','log_loss']}))
    pd.DataFrame(seeds).to_csv(folder/'seed_sensitivity.csv',index=False)
    errors=manifest.loc[manifest.split=='test',['id','task','source_group','video_seconds','transcript_words']].copy();errors['predicted_task']=[classes[i] for i in predictions['neural_fusion'].argmax(1)];errors['correct']=errors.task==errors.predicted_task;errors['confidence']=predictions['neural_fusion'].max(1);errors.to_csv(folder/'fusion_cases.csv',index=False)
    # Fixed source-ID ordering, one per activity plus errors; no best-looking case selection.
    test_manifest=manifest[manifest.split=='test'].reset_index(drop=True);case_indices=[]
    for c in classes:case_indices.append(int(test_manifest.index[test_manifest.task==c][0]))
    case_indices+=list(np.flatnonzero(predictions['neural_fusion'].argmax(1)!=y))
    cases=[]
    for i in dict.fromkeys(case_indices):
        r=test_manifest.iloc[i];cases.append(dict(id=r.id,source_group=r.source_group,original_url=r.original_url,observed_activity=r.task,
            predicted_activity=classes[int(predictions['neural_fusion'][i].argmax())],
            probabilities={c:float(predictions['neural_fusion'][i,j]) for j,c in enumerate(classes)},
            thumbnail=f'data/processed/thumbnails/{r.id}.jpg',transcript_excerpt=r.transcript[:600],
            duration_seconds=float(r.video_seconds),audio_seconds=float(r.audio_seconds),split='test'))
    (folder/'demo_cases.json').write_text(json.dumps(dict(mode='Saved held-out prediction replay; raw-media CLI is separately verified.',selection='First source-ID-sorted test recording per class, then every fusion error, duplicates removed.',cases=cases),indent=2))
    evidence=dict(author={'name':'Ahmed Barakat','student_id':'202200168'},dataset=json.loads((ROOT/'data/processed/extraction.json').read_text()),
        source_provenance=json.loads((ROOT/'data/source/provenance.json').read_text()),
        cohort=dict(total=len(manifest),unique_sources=int(manifest.source_group.nunique()),class_counts=manifest.task.value_counts().to_dict(),split_counts=manifest.split.value_counts().to_dict(),
            duration_minutes=float(manifest.video_seconds.sum()/60),exclusions=pd.read_csv(ROOT/'data/processed/exclusions.csv').to_dict('records'),
            source_group_sizes=manifest.groupby('source_group').size().value_counts().sort_index().to_dict(),
            max_recordings_per_source_group=int(manifest.groupby('source_group').size().max()),
            fps_distribution=manifest.fps.round(3).value_counts().sort_index().to_dict(),
            identical_video_hash_duplicates=int(manifest.video_sha256.duplicated().sum()),
            subtitle_cues_outside_clip=int(manifest.subtitle_outside_clip.sum()),
            max_audio_video_duration_difference_seconds=float(abs(manifest.audio_seconds-manifest.video_seconds).max()),
            max_metadata_video_duration_difference_seconds=float(abs(manifest.metadata_duration_difference_seconds).max())),
        selection=selection,metrics=detail,macro_f1_intervals=intervals,paired_fusion_vs_validation_selected_unimodal=paired,seed_sensitivity=seeds,
        limitations=['Only 150 public instructional recordings and five broad activities; scores do not establish fine-grained action recognition.',
            'Source-video independence is enforced; repeated speakers/channels may remain because verified speaker IDs are unavailable.',
            'Natural speech often names the activity: text shortcuts are plausible, and fusion need not outperform text.',
            'Small test cohort: bootstrap intervals condition on this split and fitted models; no operational deployment claim.',
            'Percentile bootstrap may collapse at perfect empirical accuracy/F1; Wilson accuracy limits are also reported and do not imply population perfection.',
            'ImageNet pretraining transfers object/scene features, and frozen CNN embeddings can encode scene context rather than movement.',
            'Optical flow is adjacent-frame displacement at native FPS; camera motion and varying frame rates affect its magnitude.',
            'Wilson accuracy limits are nominal binomial limits; multiple correlated clips per original source would weaken their independence assumption.',
            'Narration can precede visible actions; whole-recording aggregation is coarsely aligned, not frame-level synchronization.',
            'Softmax probabilities are not separately calibrated.',
            'Original recordings are not labeled MIT; public raw-media redistribution license was not verified.'],
        figure_paths=[str(p.relative_to(ROOT)) for p in sorted(fig.glob('*.png'))])
    (folder/'report_evidence.json').write_text(json.dumps(evidence,indent=2))
    print(metrics[['model','accuracy','macro_f1','macro_ovr_auc']].to_string(index=False));print('Paired uncertainty',paired,flush=True)

if __name__=='__main__':main()

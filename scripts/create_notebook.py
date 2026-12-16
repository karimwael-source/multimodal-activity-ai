"""Build and execute a lightweight notebook over measured, verifiable artifacts."""
import json
import asyncio
import sys
from pathlib import Path
import nbformat
from nbclient import NotebookClient
ROOT=Path(__file__).resolve().parents[1]

def main():
    if sys.platform=='win32':asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    nb=nbformat.v4.new_notebook();nb.metadata.kernelspec=dict(display_name='Python 3',language='python',name='python3')
    cells=[nbformat.v4.new_markdown_cell('# Narrated activity recognition\nAhmed Barakat — 202200168; Karim Wael — 202202212\n\nReal video, original audio and matching speech transcripts. This notebook displays saved experiment evidence; full acquisition/extraction/training commands are in README.md.'),
        nbformat.v4.new_code_cell("from pathlib import Path\nimport json, numpy as np, pandas as pd\nfrom IPython.display import display, Image\nROOT = Path.cwd()\nmanifest = pd.read_csv(ROOT/'data/processed/manifest.csv')\nassert manifest.groupby('source_group').split.nunique().max() == 1\ndisplay(manifest.groupby(['task','split']).size().unstack())"),
        nbformat.v4.new_markdown_cell('## Observations and source provenance\nEvery retained sample supplies all three modalities from the same source recording. Source-video separation is verified; speaker independence is not established.'),
        nbformat.v4.new_code_cell("provenance=json.loads((ROOT/'data/source/provenance.json').read_text())\nprint(provenance['license_scope'])\ndisplay(manifest[['id','task','source_group','video_seconds','audio_seconds','transcript_words','split']].head())\nprint(manifest.iloc[0].transcript[:500])"),
        nbformat.v4.new_code_cell("metrics=pd.read_csv(ROOT/'results/seed_42/metrics.csv')\ndisplay(metrics[['model','accuracy','macro_precision','macro_recall','macro_f1','macro_ovr_auc']])\nprint(json.loads((ROOT/'results/seed_42/selection.json').read_text())['best_unimodal'])"),
        nbformat.v4.new_code_cell("display(Image(filename=str(ROOT/'results/seed_42/figures/model_comparison.png')))\ndisplay(Image(filename=str(ROOT/'results/seed_42/figures/confusion_matrices.png')))"),
        nbformat.v4.new_markdown_cell('## Paired uncertainty and initialization sensitivity\nThe unimodal comparator is selected using validation only. Intervals resample source recordings within class and condition on these trained models and this split.'),
        nbformat.v4.new_code_cell("print(json.dumps(json.loads((ROOT/'results/seed_42/paired_comparison.json').read_text()),indent=2))\ndisplay(pd.read_csv(ROOT/'results/seed_42/seed_sensitivity.csv'))"),
        nbformat.v4.new_code_cell("verification=json.loads((ROOT/'results/seed_42/verification.json').read_text())\nassert verification['status']=='PASS'\nprint('Restored checkpoint checks:',verification['model_checks'])\nprint('Unique sources:',verification['source_groups'])\ndisplay(Image(filename=str(ROOT/'results/seed_42/figures/text_features.png')))"),
        nbformat.v4.new_markdown_cell('## Limits\nFive broad tasks and few independent recordings cannot establish general activity-recognition performance. Speech often names the activity; text may outperform fusion. These are measured research results, not a real-time or safety-critical deployment. No public raw-media redistribution license is asserted.')]
    nb.cells=cells;NotebookClient(nb,timeout=120,kernel_name='python3',resources={'metadata':{'path':str(ROOT)}}).execute()
    nbformat.write(nb,ROOT/'Activity_Experiment.ipynb');print('Executed notebook saved')

if __name__=='__main__':main()

# Multimodal activity classification

Ahmed Barakat — **202200168**; Karim Wael — **202202212**. Multimedia Analytics, Fall 2026.

This experiment classifies five narrated human activities using the actual video, its recorded soundtrack, and its matching speech transcript. The NIV paper describes 150 source recordings: changing a car tire, making coffee, performing CPR, jump-starting a car, and repotting a plant. The official corrected archive actually supplies 149 recordings; `repot_0026` is absent from both its media and source-URL metadata and is recorded as an exclusion. These broad activity labels are distinct from the dataset's finer procedural step annotations. No synthetic audio, fabricated text, or unrelated modality joins are used.

## Experiment

- **Video:** frozen ImageNet ResNet18 features from 32 uniformly spaced frames, pooled by mean and standard deviation; dense Farneback optical flow on adjacent frames at the same anchors. The optical-flow branch captures apparent movement, including camera motion, rather than only scene appearance.
- **Audio:** the original soundtrack, decoded by FFmpeg to mono 16 kHz; 40 MFCCs, 40 temporal MFCC deltas, and seven spectral descriptors, pooled by mean and standard deviation.
- **Text:** actual manually corrected speech subtitles, with the publisher's CPR erratum applied. TF-IDF unigrams/bigrams are fitted on training transcripts only. Metadata labels, filenames, and video titles are not text features.
- **Fusion:** each feature branch projects to 64 units with layer normalization, ReLU and dropout; concatenation feeds a 64-unit dense classifier. Only this compact network is trained; CNN weights remain frozen.
- **Comparisons:** logistic and neural video/audio/text baselines, logistic fusion, deep fusion, and three retrained branch-removal ablations. Primary seed 42; deep fusion additionally repeats seeds 43/44.
- **Evaluation:** the same valid recordings across models; 60/20/20 training/validation/test split grouped by original YouTube source ID. Validation governs early stopping/model selection. Metrics include accuracy, macro precision/recall/F1, per-class scores, confusion matrices and one-versus-rest AUC. Paired source-video bootstrap evaluates fusion against the validation-selected unimodal baseline.

The measured local experiment retains all149 available recordings:89 training,30 validation and30 test (six test recordings per class). Deep fusion, neural text and neural video each classify30/30 test recordings correctly. Audio logistic regression classifies14/30 correctly; neural audio classifies8/30. Thus the experiment **does not demonstrate a fusion advantage** over text/video baselines. A nominal95% Wilson accuracy interval for30/30 is88.65–100%; the empirical perfect-score bootstrap is degenerate and does not imply population certainty. The full measured comparison is in `results/seed_42/metrics.csv`.

## Reproduce

Use Python 3.11, FFmpeg on PATH, and the versions in `requirements.txt`. A CUDA GPU accelerates frozen CNN extraction; small classifier training runs on CPU with four threads. Original media uses approximately 2.4 GiB compressed; keep at least 10 GiB free for source and extracted data.

Fresh video extraction downloads approximately 45 MB of official ImageNet ResNet18 weights on its first use unless already cached. Compact feature replay needs neither the original media nor this encoder download.

```powershell
python -m venv .venv
.venv/Scripts/Activate.ps1
python -m pip install -r requirements.txt
python scripts/download_data.py
python -m unittest discover -s tests -v
python -m activity.features
python -m activity.train --seed 42
python -m activity.train --seed 43
python -m activity.train --seed 44
python -m activity.evaluate
python scripts/verify_results.py
python scripts/verify_fresh_inference.py
python scripts/create_notebook.py
```

`run_pipeline.ps1` performs this sequence. Data acquisition and per-recording feature extraction are resumable at completed-file boundaries. A failed partial download is not treated as a complete archive. Only load these project-produced joblib/checkpoint files; Python pickle-based formats should not be loaded from untrusted sources.

For new media, provide the recording and its **clip-relative real speech subtitles**:

```powershell
python scripts/predict_new.py --video path/to/recording.mp4 --transcript-srt path/to/speech.srt
```

For compact offline replay without downloading the raw recordings, choose an ID from `data/processed/manifest.csv`:

```powershell
python scripts/predict_new.py --cached-id changing_tire_0005
```

Both restore saved preprocessing and classifier weights and output all five probabilities. Cached replay uses already extracted real features; it does not demonstrate new video decoding. `fresh_inference_verification.json` separately verifies raw held-out media decoding against the cache and frozen predictions.

## Files and evidence

- `data/source/provenance.json`: official URLs, acquisition date, byte sizes, SHA-256 hashes, erratum and license scope.
- `data/processed/manifest.csv`: source IDs and URLs, original clip offsets, modality paths, actual speech text, duration/quality checks, hashes and splits.
- `data/processed/features.npz`: aligned numeric video/audio features; `cache/` retains per-recording provenance for extraction recovery.
- `data/processed/exclusions.csv`: every exclusion and reason, including missing/silent audio or missing real subtitles.
- `models/seed_*/`: training-fitted TF-IDF/scalers and real classifier checkpoints.
- `results/seed_42/metrics.csv`, `detailed_metrics.json`, `*_predictions.csv`, `paired_comparison.json`: measured results and uncertainty.
- `results/seed_42/figures/`: cohort, comparison, confusion, ROC, learning curves and text-weight diagnostics.
- `results/seed_42/report_evidence.json`: report-ready machine-readable evidence.
- `results/seed_42/verification.json`: independent metric and checkpoint-replay checks.
- `Activity_Experiment.ipynb`: executed, reproducible analysis of actual saved results.

## Interpretation limits

This is broad whole-recording activity classification, not temporal action localization or real-time safety monitoring. Narration and action can be offset within a recording. Naturally spoken activity names can make text highly predictive; this is an observed-speech shortcut risk, not permission to construct transcripts from labels. Strong text performance may leave no measurable fusion improvement. The test set is small. Source-video separation does not establish speaker/channel separation; verified speaker identities are not supplied. Probabilities are not independently calibrated. Always show unimodal comparisons and uncertainty rather than claiming multimodal superiority by design.

## Data and licensing

Original research: Alayrac et al., *Unsupervised Learning from Narrated Instruction Videos*, CVPR 2016. [Official page](https://www.di.ens.fr/willow/research/instructionvideos/) and [paper](https://arxiv.org/abs/1506.09215).

Download the [corrected original release](https://www.di.ens.fr/willow/research/instructionvideos/data_new.tar.gz) and [corrected CPR subtitles](https://www.di.ens.fr/willow/research/instructionvideos/manual_cpr.tar.gz). The archive contains task excerpts, whose original source offsets are preserved. Publisher metadata corrections override embedded tire/coffee metadata; the `.xgtf` frame rate is not trusted.

Two additional temporal audit details are preserved: `changing_tire_0020` manual SRT uses original-video timestamps, so its80-second source offset is subtracted into a separate corrected sidecar. `changing_tire_0012` genuinely contains video about6.5seconds longer than its audio, within the predeclared max(3seconds,3%) duration tolerance; the original streams are retained. The manifest records these corrections, duration differences and any outside-clip subtitle cues.

The original repository explicitly licenses its **code** under MIT. A separate explicit raw-recording redistribution license was not identified on the official release page. This project does not label the recordings MIT, CC0, or public domain. The recordings are used from the official research release for attributed educational analysis. Public rehosting of raw media is not covered by a verified permission here; provide source links/acquisition instructions and the project's own outputs separately. Original video creators retain their rights. No cloud publication or email occurs in the pipeline.

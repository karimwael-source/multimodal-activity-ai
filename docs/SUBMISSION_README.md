# Human activity recognition submission

Ahmed Barakat — 202200168; Karim Wael — 202202212

The main report is `docs/Ahmed_Barakat_202200168_Activity_Report.docx`. The Python source implements video CNN features plus optical flow, original-audio MFCC and spectral descriptors, matching-transcript TF-IDF, and deep feature fusion. The notebook and `results/` folders contain the measured model comparisons.

## Small attachment and full dataset

The submission ZIP is checked against a strict **20,000,000-byte** limit. It contains the code, Word report, experiment notebook, trained classifiers, preprocessing, saved predictions, figures, and the aligned numeric feature cache with real transcripts. The original media and Python environment are omitted to meet the limit.

This is sufficient to replay the saved classifiers and recompute the reported metrics. It does not replace the original videos for fresh CNN, optical-flow, or audio extraction. The complete acquisition and training instructions are in `README.md`.

## Original dataset access

- Publisher page: https://www.di.ens.fr/willow/research/instructionvideos/
- Corrected release: https://www.di.ens.fr/willow/research/instructionvideos/data_new.tar.gz
- Corrected CPR subtitles: https://www.di.ens.fr/willow/research/instructionvideos/manual_cpr.tar.gz

The download script obtains the original recordings and required corrections. `data/source/provenance.json` records the actual downloaded files and their checksums. The source archive is about 2.4 GB; it cannot fit in a 20 MB attachment.

The Google Drive dataset delivery folder is https://drive.google.com/drive/folders/1TBKle77D6-9KjlVvRtQslsWvPmO8-88T . Upload completeness is recorded in `docs/cloud_delivery.json`; all 52 numbered parts, `dataset_parts.json`, `reassemble_dataset.py`, and the corrected CPR archive are required. Run the reconstruction script after downloading every part; it verifies each part and the reconstructed archive. The original media retain their respective rights; the source-code MIT license is not asserted to cover the recordings. Drive sharing permissions have not been changed.

The project folder is https://drive.google.com/drive/folders/1Ncl9j9zz5tSogJ7I9bM8_wlVu4fDyWUO . The executed Colab notebook is https://colab.research.google.com/drive/1Su2ZPSYWw_TFcWeEIQbcTY_kiHEQASnq . Classifiers were genuinely retrained there using the same real extracted features and aligned transcripts. All 11 contract tests and 13 checkpoint replay checks passed. Exported Colab predictions and measurements are under `results/colab`; the report distinguishes these from the original local run. Neural audio accuracy was 26.7% locally and 33.3% in Colab; fusion, video and text each scored 30/30 in both runs. Raw media features were not re-extracted in Colab.

## Verify the results locally

Follow the environment setup in the project README, then run:

```powershell
python scripts/verify_results.py
```

This restores the saved classifiers, recomputes probabilities and checks the measured metrics against their saved values. It uses the bundled feature cache and transcript manifest, so it does not need the full media download. Fresh media inference and full retraining require the original recordings and the pretrained image encoder weights described in the README.

The report describes broad whole-recording activity classification. It does not claim temporal action localization, speaker independence, or real-time safety monitoring. Any conclusion about fusion is based on actual held-out results and their uncertainty.

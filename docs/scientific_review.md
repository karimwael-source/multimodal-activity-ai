# Independent scientific review

Final artifact review, 29 November 2026. Experiment author: Ahmed Barakat, 202200168. Reviewed the implementation, completed manifest, all 11 seed-42 prediction files, saved verification and comparison results, `report_evidence.json`, `scripts/build_report.py`, and the actual text and tables extracted from `Ahmed_Barakat_202200168_Activity_Report.docx`. Implementation and report-builder files were not edited by this reviewer. Page-layout review is a separate check.

**Conclusion:** the observed results and report's principal interpretation are supported. No substantive scientific blocker was identified. Fusion, video and text all classify the 30 held-out recordings correctly; this experiment does **not** establish a fusion advantage. Two minor report corrections are listed below.

## Requirement coverage

| Requirement | Observed implementation and scope |
|---|---|
| CNN appearance and motion | Frozen ImageNet ResNet18 features at 32 distributed anchors, temporal mean/std, plus adjacent-frame dense Farneback flow: 1,052 video inputs. The visual encoder is not trained end to end on this dataset. |
| Real audio MFCC and spectral features | Original soundtrack decoded to mono 16 kHz; 40 MFCCs, 40 deltas and seven spectral descriptors, each pooled by mean/std: 174 inputs. |
| Corresponding text | Matching manual speech subtitles, publisher CPR correction and documented 80-second timestamp correction for changing_tire_0020. Alignment is at whole-recording resolution, not synchronous action-step alignment. |
| Deep fusion | Learned 64-unit modality projections, concatenation and a learned dense classification head; unimodal networks, logistic baselines and three retrained branch-removal ablations. |
| Leakage controls | Source-ID/content-hash grouping, training-only scalers and TF-IDF, validation-only early stopping and comparator selection. |
| Missing modalities | Complete-case input checks and a common retained cohort. Retrained ablations do not demonstrate handling a missing branch at inference time. |

The supervised five-category task differs from the original NIV paper's unsupervised discovery of procedural steps. The actual DOCX states this distinction and avoids comparing scores across these different tasks. Source and errata: [official NIV release](https://www.di.ens.fr/willow/research/instructionvideos/).

## Independently checked numerical evidence

- The manifest contains 149 distinct recording IDs, 149 distinct source-video groups and 149 distinct video SHA256 values. No ID, source group or identical-byte hash crosses a split. Each group contains one recording. This excludes the tested duplication routes, not all possible near-duplicates or repeated speakers.
- The partition contains 89 training, 30 validation and 30 test recordings. All five classes have six test examples. Training contains 18 recordings per class except repotting, with 17. One advertised source item, repot_0026, is absent from the corrected release; it was not replaced with synthetic data.
- Every seed-42 prediction CSV contains the same 149 unique IDs and matching manifest labels, source groups and partitions. All 11 models use exactly the same 30 test IDs. Probability values and sums are valid, and stored predicted labels match probability argmax.
- Accuracy, macro precision, recall, F1, one-versus-rest AUC, log loss and multiclass Brier score were recomputed directly from prediction CSVs using an independent standard-library calculation, without importing the project's metric implementation. The maximum difference from `metrics.csv` was **1.14 x 10^-8**, attributable to floating-point/CSV precision. The manifest hash matches the verification artifact.
- Neural fusion, neural video, neural text, all three branch-removal models, and the video/text/fusion logistic models each achieve 30/30 correct. Audio logistic regression achieves 14/30, macro F1 0.466733; the audio neural model achieves 8/30, macro F1 0.265556. No claim that deep learning always beats simpler models is supported.
- Validation selects neural text as the strongest unimodal comparator. Fusion-minus-text test macro F1 is 0.000. The paired, within-class source-group bootstrap has a degenerate [0.000, 0.000] interval because both models are correct on every observed test record. This is not evidence of population equivalence or zero uncertainty. The report correctly states that no fusion improvement is established.
- Fusion's nominal 95% Wilson accuracy interval is 88.6487%-100%. The report rounds it correctly and states the independence assumption. Unknown repeated speakers/channels remain relevant despite distinct source IDs.
- The saved verifier records PASS for 13 checkpoint replays, with maximum probability differences below 3 x 10^-8. These include fusion seeds 43 and 44. A separate saved fresh-extraction check passes for one held-out recording. The reviewer inspected these artifacts rather than claiming a second independent full checkpoint replay or full media re-extraction.

## Minor corrections requested

1. **P3 - replace stale hardcoded duration values.** The DOCX and builder state that changing_tire_0012 lasts 295.50 seconds with 288.94 seconds of audio. The final manifest gives **295.52 seconds** and **289.0188125 seconds** respectively: a 6.5011875-second difference, approximately 2.20%. Use 295.52/289.02 or calculate the values from the manifest. This does not change the stated acceptance within the 3% tolerance.
2. **P3 - fix singular exclusion wording.** Replace "There are 1 excluded recordings" with "One advertised recording is unavailable in the corrected release." This is more precise than implying an available recording failed a model-dependent test.

Both corrections were sent to the report author. The review does not edit the builder or assert that a later regenerated document has already incorporated them.

## Resolved earlier findings and retained limitations

The earlier duplicate-content concern is resolved: code now merges identical-byte source groups before splitting and asserts hash-level split integrity. The final data contain no duplicate video hashes. The earlier stale-cache concern is resolved in code: current video/subtitle hashes and an extractor/settings/dependency signature must match before cache reuse. Keep the signature updated when feature extraction changes.

Native frame rates range from 23.976 to 59.94 FPS. One-frame flow measures displacement per frame, not standardized velocity; resizing and camera motion also affect it. The report acknowledges these limitations. Temporal pooling loses procedural order and sparse visual sampling can exploit scene/tool context. There is no evidence that the classifier measures the correctness or safety of an activity.

The strongest text coefficients include tire/jack, coffee/espresso, chest/compressions, battery/positive and soil/plant. These plausible speech terms support the report's warning that narration identifies the topic directly. They do not establish temporal movement understanding. Text and audio are related observations of the same soundtrack, not independent information sources.

Seeds 42/43/44 share the same split and measure training randomness only. The report correctly avoids describing them as cross-validation. Bootstrap intervals condition on these fitted models and this test set; six test recordings per class are insufficient for broad reliability claims. Manual transcripts, complete-case selection, unknown speaker/channel overlap and untested recording conditions constrain deployment relevance. No observed accuracy benefit can be attributed to adding audio, text or video when all corresponding ablations already achieve the ceiling.

The DOCX preserves the material qualifications above, reports the verified metric values, and does not assert an unverified raw-video redistribution license. Dataset availability instructions and experiment reproducibility are distinct from permission to publicly rehost source media. This review concerns the activity experiment only and does not establish completion of any separate Alzheimer MRI/clinical-data project.

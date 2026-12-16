"""Create the Word report from completed, verified experiment outputs only.

Run with the bundled document Python runtime. Rendering is a separate QA step.
"""
import json
from pathlib import Path
import csv
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results/seed_42'
NAMES = {
    'neural_video': 'Video neural network', 'neural_audio': 'Audio neural network',
    'neural_text': 'Text neural network', 'neural_fusion': 'Deep multimodal fusion',
    'logistic_video': 'Video logistic regression', 'logistic_audio': 'Audio logistic regression',
    'logistic_text': 'Text logistic regression', 'logistic_fusion': 'Fusion logistic regression',
    'no_video': 'Deep fusion without video', 'no_audio': 'Deep fusion without audio',
    'no_text': 'Deep fusion without text',
}
CLASSES = {'changing_tire': 'Changing a tire', 'coffee': 'Making coffee',
           'cpr': 'Performing CPR', 'jump_car': 'Jump starting a car', 'repot': 'Repotting a plant'}


def load(name):
    return json.loads((RESULTS / name).read_text(encoding='utf-8'))


def pct(value):
    return f'{100 * value:.1f}%'


def shade(cell, fill):
    element = OxmlElement('w:shd'); element.set(qn('w:fill'), fill)
    cell._tc.get_or_add_tcPr().append(element)


def table(doc, headers, rows, widths):
    t = doc.add_table(rows=1, cols=len(headers)); t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for col, width in zip(t.columns, widths):
        col.width = Inches(width)
    for cell, title, width in zip(t.rows[0].cells, headers, widths):
        cell.width = Inches(width); cell.text = title; shade(cell, 'E7EDF2')
        for r in cell.paragraphs[0].runs: r.bold = True
    repeat = OxmlElement('w:tblHeader'); t.rows[0]._tr.get_or_add_trPr().append(repeat)
    for row in rows:
        cells = t.add_row().cells
        for cell, value, width in zip(cells, row, widths):
            cell.width = Inches(width); cell.text = str(value)
    for row in t.rows:
        no_split = OxmlElement('w:cantSplit'); row._tr.get_or_add_trPr().append(no_split)
        for j, cell in enumerate(row.cells):
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            prop = cell._tc.get_or_add_tcPr()
            borders = OxmlElement('w:tcBorders')
            for edge in ['top', 'left', 'bottom', 'right']:
                b = OxmlElement('w:' + edge)
                for key, value in [('val', 'single'), ('sz', '4'), ('color', 'D9D9D9')]:
                    b.set(qn('w:' + key), value)
                borders.append(b)
            prop.append(borders)
            margins = OxmlElement('w:tcMar')
            for edge in ['top', 'left', 'bottom', 'right']:
                m = OxmlElement('w:' + edge); m.set(qn('w:w'), '90'); m.set(qn('w:type'), 'dxa'); margins.append(m)
            prop.append(margins)
            for p in cell.paragraphs:
                p.paragraph_format.space_after = Pt(1); p.paragraph_format.space_before = Pt(1)
                if j: p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                for run in p.runs: run.font.size = Pt(9)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)
    return t


def paragraph(doc, text):
    return doc.add_paragraph(text)


def figure(doc, name, caption, width=6.35):
    path = RESULTS / 'figures' / name
    if not path.exists(): raise FileNotFoundError(path)
    p = doc.add_paragraph(); p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(path), width=Inches(width))
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for drawing in p._p.iter(qn('wp:docPr')): drawing.set('descr', caption)
    p = doc.add_paragraph(caption, style='Caption')
    p.paragraph_format.space_after = Pt(8)


def heading(doc, title, page=False):
    if page: doc.add_page_break()
    doc.add_heading(title, level=1)


def main():
    evidence = load('report_evidence.json'); verification = load('verification.json'); config = load('config.json')
    if verification.get('status') != 'PASS': raise RuntimeError('Report requires successful checkpoint and metric verification')
    metrics = evidence['metrics']; fusion = metrics['neural_fusion']; selection = evidence['selection']
    baseline_name = selection['best_unimodal']; baseline = metrics[baseline_name]
    cohort = evidence['cohort']; paired = evidence['paired_fusion_vs_validation_selected_unimodal']
    delta = fusion['macro_f1'] - baseline['macro_f1']; ci = paired['macro_f1_difference']
    if ci['low'] > 0:
        interpretation = 'The paired test-set interval favors fusion on this split, although the small cohort limits generalization.'
    elif ci['high'] < 0:
        interpretation = 'The paired test-set interval favors the unimodal baseline on this split; fusion does not improve performance here.'
    else:
        interpretation = 'The paired interval includes zero, so this experiment does not establish that fusion improves performance.'
    doc = Document(); sec = doc.sections[0]
    sec.page_width = Inches(8.27); sec.page_height = Inches(11.69)
    sec.top_margin = Inches(.67); sec.bottom_margin = Inches(.67)
    sec.left_margin = Inches(.8); sec.right_margin = Inches(.8)
    for name in ['Normal', 'Title', 'Subtitle', 'Heading 1', 'Heading 2', 'Caption']:
        style = doc.styles[name]; style.font.name = 'Calibri'; style.font.color.rgb = RGBColor(0, 0, 0)
        for border in list(style.element.iter(qn('w:pBdr'))):
            border.getparent().remove(border)
    doc.styles['Normal'].font.size = Pt(10.5)
    doc.styles['Normal'].paragraph_format.space_after = Pt(7)
    doc.styles['Normal'].paragraph_format.line_spacing = 1.08
    doc.styles['Title'].font.size = Pt(25)
    doc.styles['Heading 1'].font.size = Pt(16)
    doc.styles['Heading 2'].font.size = Pt(12)
    doc.styles['Caption'].font.size = Pt(9)
    doc.core_properties.author = 'Ahmed Barakat; Karim Wael'
    doc.core_properties.title = 'Human Activity Recognition Using Video Audio and Transcripts'
    footer = sec.footer.paragraphs[0]; footer.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    footer.add_run('Ahmed Barakat 202200168 | Karim Wael 202202212 | ')
    field = OxmlElement('w:fldSimple'); field.set(qn('w:instr'), 'PAGE'); footer._p.append(field)
    for run in footer.runs: run.font.size = Pt(8)

    doc.add_paragraph('Human Activity Recognition Using Video Audio and Transcripts', style='Title')
    paragraph(doc, 'Project 2  |  Multimedia Analytics  |  29 November 2026')
    paragraph(doc, 'Ahmed Barakat — 202200168\nKarim Wael — 202202212')
    heading(doc, 'Objective and principal findings')
    paragraph(doc, f'I classified five broad activities from {cohort["total"]} real narrated instructional recordings. '
        'Each example combines a video, its original soundtrack, and a matching speech transcript. '
        'The implementation uses CNN appearance features and optical flow, MFCC and spectral audio descriptors, '
        'TF-IDF text features, and a fully connected multimodal classifier.')
    paragraph(doc, f'Deep fusion achieved {pct(fusion["accuracy"])} accuracy and {fusion["macro_f1"]:.3f} macro F1 '
        f'on {fusion["n"]} held-out recordings. The strongest unimodal model selected using validation data was '
        f'{NAMES[baseline_name].lower()}, with test macro F1 {baseline["macro_f1"]:.3f}. {interpretation}')
    table(doc, ['Held-out comparison', 'Accuracy', 'Macro F1', 'Macro AUC'],
          [[NAMES[n], pct(metrics[n]['accuracy']), f'{metrics[n]["macro_f1"]:.3f}', f'{metrics[n]["macro_ovr_auc"]:.3f}']
           for n in ['neural_video', 'neural_audio', 'neural_text', 'neural_fusion']], [3.1, 1.0, 1.0, 1.0])
    heading(doc, 'Dataset and prediction task')
    paragraph(doc, 'The Narrated Instruction Videos release by Alayrac and colleagues supplies videos for changing a tire, '
        'making coffee, CPR, jump starting a car, and repotting a plant [1, 2]. I use the broad activity category as the '
        'target. This is a supervised whole-recording classification experiment, distinct from the original paper\'s '
        'unsupervised discovery of procedural steps. Its published scores are therefore not directly comparable.')
    paragraph(doc, f'The retained cohort contains {cohort["unique_sources"]} unique source-video IDs and '
        f'{cohort["duration_minutes"]:.1f} minutes of video. '
        f'The exclusion log contains {len(cohort["exclusions"])} source-release omission; details are recorded in exclusions.csv. '
        'No generated audio or label-derived transcript is used.')

    heading(doc, 'Aligned data and cohort construction', page=True)
    paragraph(doc, 'The video identifier joins each recording to its manual speech subtitle file. Audio is decoded from '
        'that same recording. Most subtitle cues are relative to the released excerpt. For changing_tire_0020, '
        'the source-time cues are shifted by the documented 80-second excerpt offset; original subtitles are preserved. '
        'This recovers 103 genuine cues within the clip. Whole-recording pooling provides coarse alignment. '
        'It does not assume that spoken instructions and visible actions occur at exactly the same instant.')
    paragraph(doc, 'The corrected full release and publisher\'s separate CPR subtitle correction are used. '
        'The publisher also corrects frame-rate metadata and warns against relying on the annotation file frame rates [1]. '
        'Acquisition URLs, archive checksums, source URLs, excerpt offsets, media hashes, and extraction versions are saved.')
    paragraph(doc, f'The study describes {evidence["dataset"].get("advertised_source_videos", 150)} recordings, but the '
        f'downloaded corrected archive contains {evidence["dataset"]["source_videos"]}. The recording repot_0026 is '
        'absent from both its media and source-URL lists. This is a source-release discrepancy, not a model-dependent '
        'exclusion. The missing item is documented and has not been replaced or synthesized.')
    with (ROOT/'data/processed/manifest.csv').open(encoding='utf-8', newline='') as f: records = list(csv.DictReader(f))
    table(doc, ['Activity', 'Train', 'Validation', 'Test', 'Total'],
          [[CLASSES.get(c, c), *[sum(r['task'] == c and r['split'] == s for r in records) for s in ['train', 'validation', 'test']],
            sum(r['task'] == c for r in records)] for c in config['classes']], [2.8, .8, 1.0, .8, .8])
    figure(doc, 'cohort.png', 'Figure 1. Retained recordings in the common training, validation and test partitions.', 6.15)
    paragraph(doc, 'Checks reject missing source metadata, absent or unusable speech, silent or nonfinite audio, '
        'insufficient decoded frames, and material audio/video duration mismatch. Every model uses the same accepted '
        'recordings. Exclusions are determined by these input checks rather than by model performance. '
        'Changing_tire_0012 has a 295.52-second video stream and 289.02-second audio stream, a 2.2% mismatch '
        'within the predeclared 3% tolerance. The genuine streams are retained without synthetic padding.')

    heading(doc, 'Feature extraction and deep fusion', page=True)
    doc.add_heading('Video appearance and motion', level=2)
    paragraph(doc, 'A frozen ImageNet-pretrained ResNet18 extracts 512 appearance features from each of 32 uniformly '
        'spaced anchor frames [3]. The supplied torchvision preprocessing is applied. Temporal means and standard '
        'deviations produce 1,024 appearance values. At each anchor, Farneback optical flow is computed between '
        'adjacent grayscale frames resized to 112 by 112 pixels [4]. Fourteen motion descriptors summarize magnitude '
        'and direction; pooling their means and standard deviations adds 28 values. The video branch therefore has '
        '1,052 inputs. Optical flow includes camera motion and is not a pure measure of human movement.')
    doc.add_heading('Audio and speech text', level=2)
    paragraph(doc, 'FFmpeg decodes the original audio to mono at 16 kHz. The audio branch combines 40 MFCCs, '
        '40 temporal MFCC deltas, and seven spectral descriptors: centroid, bandwidth, rolloff, flatness, zero-crossing '
        'rate, RMS energy, and entropy. Means and standard deviations yield 174 features. Extraction uses a 1,024-sample '
        'FFT, 512-sample hop, and 64 mel bands. No automatic speech synthesis or external audio substitution is used.')
    paragraph(doc, f'The text branch fits a TF-IDF vocabulary on training transcripts only, using unigrams and bigrams, '
        f'English stop words, sublinear term frequency, and at most 2,000 terms. The fitted branch has '
        f'{config["feature_dimensions"][2]:,} features. Filenames, task metadata, and video titles are not appended to speech. '
        'Naturally spoken activity names remain in the transcripts and may provide a strong shortcut.')
    doc.add_heading('Classifier architecture', level=2)
    paragraph(doc, 'Training-fitted standardization is applied separately to video and audio, with standardized values '
        'clipped to the interval from -10 to 10. Each branch projects its input to 64 units using a linear layer, '
        'layer normalization, ReLU and 0.35 dropout. Concatenating the three branch vectors produces 192 values. '
        'The classification head uses a 64-unit ReLU layer, dropout and five output logits; softmax gives the reported '
        'class probabilities. The pretrained CNN remains frozen; the projection layers and classifier are trained.')
    table(doc, ['Branch', 'Extracted features', 'Learned projection'],
          [['Video', '1,024 CNN + 28 flow', '64 units'], ['Audio', '174 pooled descriptors', '64 units'],
           ['Text', f'{config["feature_dimensions"][2]:,} TF-IDF terms', '64 units'],
           ['Fusion', 'Concatenation of projections', '192 to 64 to 5']], [1.0, 3.3, 1.8])

    heading(doc, 'Experimental protocol', page=True)
    paragraph(doc, 'The split uses seed 42, stratifies by activity, and assigns original source-video IDs to '
        'training, validation and testing in a 60/20/20 ratio. Frames and excerpts are not split as independent '
        'examples. A source ID cannot appear in more than one partition. The supplied metadata does not establish '
        'speaker or channel independence, so I do not claim either.')
    paragraph(doc, 'Both feature scalers and TF-IDF vocabulary are fitted only on training data. Neural models use '
        'AdamW, learning rate 0.001, weight decay 0.01, batches of 16, inverse-frequency training class weights, '
        'and gradient clipping at norm 5. Training allows up to 250 epochs with patience 35. The checkpoint with '
        'lowest validation cross-entropy is restored. Logistic baselines use C equal to 1 and balanced class weights.')
    paragraph(doc, 'Validation macro F1 selects the strongest unimodal comparator, breaking ties by validation '
        'log loss. The fused architecture and comparison are fixed before test evaluation. The additional seeds '
        '43 and 44 change training randomness while keeping the data split fixed. They measure initialization '
        'sensitivity, not variation across independently sampled datasets. Three retrained ablations omit one '
        'modality at a time; they do not simulate a missing branch at inference time.')
    figure(doc, 'learning_curves.png', 'Figure 2. Validation trajectories for the neural models. Test performance is not used for early stopping.', 6.35)
    paragraph(doc, 'Accuracy measures the fraction of correctly classified recordings. Macro precision, recall and '
        'F1 weight all five classes equally; macro recall is balanced accuracy when all classes are present. '
        'Macro one-versus-rest ROC AUC measures ranking. Confusion matrices and per-class results expose errors '
        'that averages can hide. Log loss and multiclass Brier score assess probabilistic error; probabilities '
        'have not been separately calibrated.')

    heading(doc, 'Measured performance of every model', page=True)
    order = ['logistic_video', 'neural_video', 'logistic_audio', 'neural_audio', 'logistic_text', 'neural_text',
             'logistic_fusion', 'neural_fusion', 'no_video', 'no_audio', 'no_text']
    table(doc, ['Model', 'Accuracy', 'Precision', 'Recall', 'F1', 'AUC'],
          [[NAMES[n], pct(metrics[n]['accuracy']), *[f'{metrics[n][k]:.3f}' for k in
            ['macro_precision', 'macro_recall', 'macro_f1', 'macro_ovr_auc']]] for n in order],
          [2.65, .75, .8, .65, .65, .65])
    paragraph(doc, f'All rows use the same {fusion["n"]} test recordings. Precision, recall, F1 and AUC are macro '
        'averages. The neural fusion row is the required multimodal model; the other rows establish unimodal '
        'and simpler fusion comparisons. Models are not chosen by sorting this test table.')
    figure(doc, 'model_comparison.png', 'Figure 3. Test macro F1 with percentile bootstrap intervals conditional on this split and the fitted models.', 6.05)

    heading(doc, 'Class errors and fusion comparison', page=True)
    figure(doc, 'confusion_matrices.png', 'Figure 4. Confusion matrices for deep fusion and the validation-selected unimodal comparator. Rows are true classes.', 6.35)
    table(doc, ['Fusion activity', 'Precision', 'Recall', 'F1', 'Support'],
          [[CLASSES.get(c, c), f'{m["precision"]:.3f}', f'{m["recall"]:.3f}', f'{m["f1"]:.3f}', m['support']]
           for c, m in zip(config['classes'], fusion['per_class'])], [2.8, .9, .8, .8, .8])
    paragraph(doc, f'The observed fusion-minus-{NAMES[baseline_name].lower()} macro F1 difference is '
        f'{delta:+.3f}. A paired stratified bootstrap resamples source-video groups within each class '
        f'2,000 times, applying the same draw to both models. Its 95% percentile interval is '
        f'[{ci["low"]:+.3f}, {ci["high"]:+.3f}]. {interpretation}')
    paragraph(doc, f'Fusion accuracy has a 95% Wilson interval of '
        f'[{pct(fusion["accuracy_wilson_low"])}, {pct(fusion["accuracy_wilson_high"])}]. '
        'An empirical bootstrap interval can collapse when every observed example is classified correctly. '
        'That does not imply perfect population performance. Wilson limits also assume independent observations; '
        'unknown repeated speakers remain a limitation.')

    heading(doc, 'Reliability and limitations', page=True)
    table(doc, ['Fusion training seed', 'Test accuracy', 'Macro F1', 'Macro AUC'],
          [[r['seed'], pct(r['accuracy']), f'{r["macro_f1"]:.3f}', f'{r["macro_ovr_auc"]:.3f}']
           for r in evidence['seed_sensitivity']], [2.4, 1.25, 1.25, 1.25])
    paragraph(doc, 'Instructional narration often states the task directly. Text accuracy may consequently be high '
        'even when visual action recognition is imperfect. The audio and text branches are also related because '
        'the transcript describes speech in the soundtrack. The experiment tests whether combining these observed '
        'inputs helps on this dataset; it does not prove that three independent information sources are necessary.')
    paragraph(doc, 'Appearance features can encode tools, backgrounds and settings. Sparse adjacent-frame flow '
        'does not represent the complete action sequence, and motion magnitude depends on frame rate and camera '
        'movement. Temporal pooling removes step order. A model trained here cannot be assumed to recognize '
        'arbitrary human actions, locate action boundaries, verify CPR quality or operate safely in real time.')
    paragraph(doc, 'The small test cohort and single split limit precision. The same speaker or channel may '
        'appear in different source videos. Manual transcripts give cleaner text than a deployment speech '
        'recognizer may provide. Missing modalities, background noise, transcript errors and new recording '
        'conditions require separate robustness experiments. These results support an educational benchmark '
        'comparison, not a clinical or safety-critical deployment.')
    paragraph(doc, f'Checkpoint replay and independent metric recomputation passed for '
        f'{verification["model_checks"]} saved model runs. The verification checks aligned recording IDs and labels, '
        'finite feature values, valid probability distributions, disjoint source groups, restored predictions '
        'and agreement between saved and recomputed metrics. Provenance and hashes connect results to the '
        'recordings and feature cache used in this run.')
    doc.add_heading('Data availability', level=2)
    paragraph(doc, 'The publisher provides the corrected research archive and subtitle erratum [1]. '
        'The original dataset is delivered separately from the small code-and-results attachment. '
        'Download all 52 numbered parts, the checksum manifest and reconstruction script from the dataset '
        'delivery folder, then run reassemble_dataset.py. The script verifies each part and the complete '
        '2,551,237,632-byte archive. The publisher\'s corrected CPR subtitles are supplied separately. '
        'Current upload completeness is recorded in docs/cloud_delivery.json; all parts are required.')
    paragraph(doc, 'Dataset delivery: https://drive.google.com/drive/folders/1TBKle77D6-9KjlVvRtQslsWvPmO8-88T '
        'Original media retain their respective rights; the source code MIT license is not asserted to cover videos.')

    colab_path = ROOT/'results/colab/seed_42/metrics.csv'
    if colab_path.exists():
        with colab_path.open(newline='', encoding='utf-8') as handle:
            colab_rows = list(csv.DictReader(handle))
        colab_verify = json.loads((ROOT/'results/colab/seed_42/verification.json').read_text())
        assert colab_verify['status'] == 'PASS' and colab_verify['model_checks'] == 13
        heading(doc, 'Google Colab replication', page=True)
        paragraph(doc, 'The classifiers were independently retrained in Google Colab through Google\'s official '
            'Colab MCP server. This replication uses the same genuine precomputed video/audio feature cache, '
            'manual speech transcripts and source-grouped split; both cache and manifest hashes match the '
            'original run. Original media were not re-extracted in Colab. All eleven contract tests and '
            'thirteen checkpoint replay checks passed in the Colab runtime.')
        paragraph(doc, 'The Colab runtime used Python 3.13.18, NumPy 2.2.6, PyTorch 2.14.1+cpu and '
            'scikit-learn 1.7.2. The original local results appear in the preceding sections; this table '
            'reports the separate Colab run. Different numerical libraries can change training trajectories, '
            'even with the same random seed and data split.')
        table(doc, ['Colab model', 'Accuracy', 'Precision', 'Recall', 'F1', 'AUC'],
            [[NAMES.get(r['model'],r['model']),pct(float(r['accuracy'])),
              f'{float(r["macro_precision"]):.3f}', f'{float(r["macro_recall"]):.3f}',
              f'{float(r["macro_f1"]):.3f}', f'{float(r["macro_ovr_auc"]):.3f}']
             for r in colab_rows], [2.85,.7,.7,.7,.6,.6])
        paragraph(doc, 'The fusion, video-only and text-only classifiers again correctly classified all '
            '30 held-out recordings. Neural audio accuracy changed from 26.7% locally to 33.3% in Colab '
            '(macro F1 from 0.266 to 0.321), while logistic audio remained at 46.7%. The additional fusion '
            'training seeds 43 and 44 also scored 30/30. These runs preserve the conclusion that fusion '
            'showed no observed advantage over the strong unimodal models on this test cohort.')
        paragraph(doc, 'Colab measurements, predictions, configuration and verification evidence are retained '
            'under results/colab. The self-contained notebook retrains the experiment and displays its '
            'newly measured results. Notebook: '
            'https://colab.research.google.com/drive/1Su2ZPSYWw_TFcWeEIQbcTY_kiHEQASnq')

    heading(doc, 'Reproduction and references', page=True)
    paragraph(doc, 'The project includes Python modules, an experiment notebook populated from the saved results, '
        'trained checkpoints, predictions, metrics, figures and an acquisition manifest. The README specifies '
        'Python 3.11, the pinned package versions and FFmpeg. Run run_pipeline.ps1 from the project directory '
        'to acquire the corrected media, extract features, train all models, evaluate them and replay checkpoints. '
        'Full extraction needs the original recordings; model replay uses the saved feature cache.')
    paragraph(doc, 'Important entry points are activity/features.py for modality extraction, activity/train.py for '
        'training, activity/evaluate.py for analysis, and scripts/verify_results.py for checkpoint and metric '
        'verification. The exact partition is stored in data/processed/manifest.csv. Primary results are in '
        'results/seed_42/metrics.csv and detailed_metrics.json. Seeds 43 and 44 have separate directories. '
        'No uploaded cloud account or email access is required to reproduce the local experiment.')
    paragraph(doc, f'Recorded runtime: Python {config["python"]}, PyTorch {config["torch"]}, '
        f'NumPy {config["numpy"]}, scikit-learn {config["sklearn"]}. '
        'The visual encoder uses the available GPU; the small neural classifiers run on CPU. '
        'Exact low-level numerical agreement can depend on hardware and library builds.')
    refs = [
        '[1] Alayrac and colleagues. Narrated Instruction Videos project page, corrected dataset and CPR erratum. '
        'https://www.di.ens.fr/willow/research/instructionvideos/ (accessed 29 November 2026).',
        '[2] Alayrac, J. B., Bojanowski, P., Agrawal, N., Sivic, J., Laptev, I., and Lacoste-Julien, S. '
        'Unsupervised Learning from Narrated Instruction Videos. CVPR, 2016. https://arxiv.org/abs/1506.09215',
        '[3] He, K., Zhang, X., Ren, S., and Sun, J. Deep Residual Learning for Image Recognition. '
        'CVPR, 2016. https://arxiv.org/abs/1512.03385',
        '[4] OpenCV documentation. Optical Flow, dense Farneback method. '
        'https://docs.opencv.org/4.x/d4/dee/tutorial_optical_flow.html (accessed 29 November 2026).',
    ]
    for ref in refs: paragraph(doc, ref)
    out = ROOT/'docs/Ahmed_Barakat_202200168_Activity_Report.docx'
    for border in list(doc.element.iter(qn('w:pBdr'))):
        border.getparent().remove(border)
    out.parent.mkdir(parents=True, exist_ok=True); doc.save(out)
    print(out)


if __name__ == '__main__':
    main()

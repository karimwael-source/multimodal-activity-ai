"""Build and inspect a submission ZIP below the user's decimal 20 MB limit."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT.parent / 'Ahmed_Barakat_202200168_Human_Activity_AI_UNDER_20MB.zip'
LIMIT = 20_000_000


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    proof_path = ROOT/'results/seed_42/verification.json'
    proof = json.loads(proof_path.read_text())
    if proof['status'] != 'PASS': raise RuntimeError('Checkpoint verification must pass before packaging')
    report = ROOT/'docs/Ahmed_Barakat_202200168_Activity_Report.docx'
    if not report.is_file(): raise FileNotFoundError(report)
    sources = set()
    for folder in ['activity', 'tests', 'scripts', 'models', 'results']:
        for path in (ROOT/folder).rglob('*'):
            if path.is_file() and '__pycache__' not in path.parts and path.suffix not in ['.pyc', '.log']:
                sources.add(path)
    for name in ['README.md', 'requirements.txt', 'run_pipeline.ps1', 'Activity_Experiment.ipynb', 'Activity_Colab.ipynb', 'Activity_Colab_Executed.ipynb']:
        path = ROOT/name
        if not path.is_file(): raise FileNotFoundError(path)
        sources.add(path)
    for name in ['manifest.csv', 'features.npz', 'exclusions.csv', 'extraction.json']:
        path = ROOT/'data/processed'/name
        if not path.is_file(): raise FileNotFoundError(path)
        sources.add(path)
    sources.add(ROOT/'data/source/provenance.json')
    for path in (ROOT/'data/processed/corrected_subtitles').glob('*.srt'): sources.add(path)
    sources.add(report)
    for path in (ROOT/'data/source').glob('*.txt'): sources.add(path)
    for name in ['SUBMISSION_README.md', 'scientific_review.md', 'cloud_delivery.json']:
        path = ROOT/'docs'/name
        if path.exists(): sources.add(path)
    manifest = {'authors': [{'name':'Ahmed Barakat','student_id':'202200168'},
                            {'name':'Karim Wael','student_id':'202202212'}],
                'format': 'ZIP with DEFLATE compression', 'limit_bytes': LIMIT,
                'contents': [{'path': str(p.relative_to(ROOT)).replace('\\', '/'),
                              'bytes': p.stat().st_size, 'sha256': sha(p)} for p in sorted(sources)],
                'excluded': ['Original video archive and extracted raw media',
                             'Python environment and pretrained ResNet18 download cache',
                             'Intermediate feature caches and document preview pages'],
                'replay': 'Saved numeric feature cache and real transcripts permit classifier replay without raw video.',
                'full_reproduction': 'Use the publisher acquisition script for fresh feature extraction.',
                'drive_status': 'No Google Drive upload or sharing link is created by this packager.'}
    index = ROOT/'docs/submission_file_manifest.json'
    index.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    sources.add(index)
    with ZipFile(DEST, 'w', compression=ZIP_DEFLATED, compresslevel=9) as archive:
        for path in sorted(sources):
            archive.write(path, str(Path(ROOT.name)/path.relative_to(ROOT)))
    with ZipFile(DEST) as archive:
        damaged = archive.testzip()
        if damaged: raise RuntimeError(f'Archive integrity failed: {damaged}')
        expected = {str(Path(ROOT.name)/p.relative_to(ROOT)).replace('\\', '/') for p in sources}
        if set(archive.namelist()) != expected: raise RuntimeError('Archive file set mismatch')
    size = DEST.stat().st_size
    if size >= LIMIT: raise RuntimeError(f'Archive exceeds 20 MB: {size:,} bytes; no compliant package claimed')
    receipt = dict(path=str(DEST), bytes=size, decimal_MB=size/1_000_000, sha256=sha(DEST),
                   files=len(sources), zip_integrity='PASS', limit_bytes=LIMIT)
    (ROOT/'docs/package_verification.json').write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__': main()

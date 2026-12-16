$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
$env:NUMBA_NUM_THREADS = '4'
python scripts/download_data.py
if ($LASTEXITCODE -ne 0) { throw 'Data acquisition failed' }
python -m unittest discover -s tests -v
if ($LASTEXITCODE -ne 0) { throw 'Contract tests failed' }
python -m activity.features
if ($LASTEXITCODE -ne 0) { throw 'Feature extraction failed' }
foreach ($experimentSeed in @(42,43,44)) {
    python -m activity.train --seed $experimentSeed
    if ($LASTEXITCODE -ne 0) { throw 'Training failed' }
}
python -m activity.evaluate
if ($LASTEXITCODE -ne 0) { throw 'Evaluation failed' }
python scripts/verify_results.py
if ($LASTEXITCODE -ne 0) { throw 'Checkpoint verification failed' }
python scripts/verify_fresh_inference.py
if ($LASTEXITCODE -ne 0) { throw 'Fresh media inference verification failed' }
python scripts/create_notebook.py
if ($LASTEXITCODE -ne 0) { throw 'Notebook execution failed' }

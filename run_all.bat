@echo off
REM Run from Anaconda Prompt:  cd /d D:\alphafold\afdb_vp_code  &&  run_all.bat
REM Part A: AlphaMissense benchmark.  Part B: replication with protein-sampling seeds 1 and 2.
REM Everything is logged to run_all.log. Safe to re-run: finished steps are skipped.
set PYTHONPATH=.
set LOG=run_all.log
echo === start %DATE% %TIME% === >> %LOG%

REM ---------- Part A: AlphaMissense ----------
if not exist AlphaMissense_aa_substitutions.tsv.gz (
  curl -L -o AlphaMissense_aa_substitutions.tsv.gz https://storage.googleapis.com/dm_alphamissense/AlphaMissense_aa_substitutions.tsv.gz >> %LOG% 2>&1
)
if not exist results\benchmark_external.json (
  python 06_benchmark_external.py --am AlphaMissense_aa_substitutions.tsv.gz --data data --preds results\predictions.csv --out results >> %LOG% 2>&1
)

REM ---------- Part B: replicates ----------
for %%S in (1 2) do (
  if not exist results_s%%S\replicate_summary.json (
    if not exist data_s%%S\features.csv.gz (
      python 01_download_data.py --out data_s%%S --humsavar data\humsavar.txt --max-proteins 300 --seed %%S >> %LOG% 2>&1
      python 02_extract_features.py --data data_s%%S --out data_s%%S\features.csv.gz >> %LOG% 2>&1
    )
    python 05_clean_conformal.py --data data_s%%S\features.csv.gz --out results_s%%S --repeats 3 >> %LOG% 2>&1
    python 07_replicate_summary.py --preds results_s%%S\clean_predictions.csv --out results_s%%S\replicate_summary.json >> %LOG% 2>&1
  )
)
echo === done %DATE% %TIME% === >> %LOG%
echo DONE. See run_all.log
pause

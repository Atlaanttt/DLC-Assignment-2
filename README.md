# Operation Night Shift

Abylaikhan Malikuly and Emil Kozhonov, Deep Learning in Cybersecurity, Assignment 2.
Label 1 means phishing for URLs and anomaly for HDFS. Seed 42. All URLs are text only.

[Team repository](https://github.com/Atlaanttt/DLC-Assignment-2) · [Read the report](https://github.com/Atlaanttt/DLC-Assignment-2/blob/main/report/DLC_A2_NightShift_report.pdf)

The three executed notebooks show the [URL experiment](part1_phishing.ipynb),
the [HDFS experiment](part2_logs.ipynb) and the [prediction demo](part3_handover.ipynb).

## Run the saved detectors

Open a terminal in the extracted project folder. The tested environment was
Python 3.13.15 on Windows with CPU execution. In PowerShell:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe predict.py --input artifacts/redteam_urls.csv --output live_urls.csv
.\.venv\Scripts\python.exe predict.py --input artifacts/test_20_blocks.csv --output live_blocks.csv
.\.venv\Scripts\python.exe -m jupyterlab
```

With the environment already active, use just `python predict.py --input new.csv --output scored.csv`.
No training or original data is needed for predictions or Part 3. The input must
have a header and exactly one column called `url` or `events`. Other columns
such as `BlockId` are preserved. Use a new output name. Events can look like
`E5 E22 E5` or a quoted list such as `"[E5,E22,E5]"`. Keep each block on one row.
The output adds a sigmoid score and an alert (1 if score >= the saved threshold).
An alert requests review. Class weighting means scores are not calibrated risks.

## Reproduce the training run

Place the following files next to the notebooks in a folder called `data`.
The submission excludes the raw datasets.

```text
data/
  PhiUSIIL_Phishing_URL_Dataset.csv
  preprocessed/
    Event_traces.csv
    anomaly_label.csv
    HDFS.log_templates.csv
```

1. Download the [PhiUSIIL data from UCI](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset) and extract the CSV.
2. From [Loghub on Zenodo](https://zenodo.org/records/8196385), extract the three files above from HDFS_v1.zip. Use the original preprocessed files.
3. In JupyterLab choose the Python kernel of the environment. Run `part1_phishing.ipynb`, then `part2_logs.ipynb`, then `part3_handover.ipynb`. Run each from the first cell. Kernel restart between notebooks frees memory. Full runs overwrite the corresponding artifacts, so keep the submitted ZIP as a backup.

The original source sizes and SHA-256 hashes are in `artifacts/url_source.json`
and `artifacts/hdfs_sources.json`. The two split manifests identify each URL
by its zero-based CSV row and domain hash, and each sampled block by its
BlockId hash. Hashes use UTF-8. The URL groups use the exact Domain field.
For HDFS, the join uses BlockId and labels from anomaly_label.csv.
The seen/unseen check uses full ordered sequences before truncation.

## Find the code

- `common.py` contains both model classes, the shared encoder and batched scoring.
- `train_utils.py` contains the training loop, validation F1 threshold, metrics and plots.
- Part 1 selects C by validation AP. The format check refits one baseline at that C.
- Part 2 trains an event-count model and a packed GRU. To draw three blocks for a live demo, run the first four code cells of Part 2, then use this cell:

```python
test.sample(3, random_state=42)[['BlockId', 'events']].to_csv('live3.csv', index=False)
```

Run `python predict.py --input live3.csv --output live3_scored.csv`.
For instructor-selected rows, use the requested test positions with `test.iloc[[0, 1, 2]]` in place of the sample expression.

The four model files are in `artifacts/`. The .pt files contain weights. The matching metadata JSON files contain the training vocabulary, length and validation threshold. Each .joblib file stores its vectorizer, fitted logistic regression and threshold. Use only trusted model files. AP means average precision. FPR divides false positives by the number of negatives, while forecasts use all inputs.

## Sources and version history

A. Prasad and S. Chandra, PhiUSIIL Phishing URL (Website), UCI, 2024 (CC BY 4.0).
[LogPAI repository](https://github.com/logpai/loghub), Loghub: A Large Collection of System Log Datasets for AI-driven Log Analytics, ISSRE 2023. Loghub is available for academic and research use under its [source terms](https://zenodo.org/records/8196385).

See the [Git history](https://github.com/Atlaanttt/DLC-Assignment-2/commits/main/)
for the code, experiments and publication. Appendix B describes the team's
contributions and how to reproduce the experiments.

The Moodle ZIP includes a Git bundle with the four publication commits for
this edition. To inspect the history offline, run the following commands
from the extracted ZIP folder:

```powershell
git clone history.bundle review-copy
git -C review-copy log --oneline
```

The newest commit in that copy identifies the submitted report. The PDF
is in the project root in the Moodle ZIP and in `report/` on GitHub.
Both versions use identical code, model files and split manifests.

# MedEntityAI — Biomedical Disease Named Entity Recognition
**Project 05 | NLP / Deep Learning portfolio research prototype**

Extract disease-name mentions and character offsets from English medical research text. This is an educational text extraction system, not a diagnosis tool; do not enter private patient information.

## 1. Start in VS Code (Windows)
Extract to **D:\MedEntityAI_Complete**. Open that folder in VS Code, then run:
```powershell
powershell -ExecutionPolicy Bypass -File .\run_all.ps1
```
The launcher reuses your active or previous working Python environment where possible, runs EDA, trains and compares two baseline models, selects on validation, evaluates on the untouched test split, exports reports, runs unit tests, logs to MLflow if available, and starts Streamlit at http://localhost:8505. It does not modify your working existing environment. If none works, it creates a local environment on D: and installs only the app dependencies. To specify your existing interpreter:
```powershell
powershell -ExecutionPolicy Bypass -File .\run_all.ps1 -Python "D:\path\to\python.exe"
```
To use the supplied trained demo directly, add `-NoTrain`; if versions differ, rerun normal training. To skip MLflow, add `-NoMLflow`. This uses SQLite rather than the old file-store backend.

## 2. What the default package actually does
- 72 **original fictional, manually annotated research-style sentences** (48 train / 12 validation / 12 untouched test). No patient data; this is a smoke-test dataset, not a real benchmark.
- Tokenization, BIO labels, span validation, EDA, train-only disease lexicon, contextual logistic regression with neighboring words and character features.
- Selects one candidate on validation exact-span micro F1; test is evaluated only for the selected candidate.
- Exact-span entity precision, recall, F1, TP/FP/FN, error analysis. Metrics are calculated by the code, never invented.
- Streamlit highlights mentions, exports CSV, displays actual test metrics. FastAPI optional. Power BI exports and DAX instructions.
- A lexicon may win on a small dataset; do not claim a deep learning model was trained from the included artifacts. The deep learning step is below.

## 3. Upgrade to real corpus and biomedical transformer
Open another terminal in the project; stop the default app with Ctrl+C if retraining. The official NCBI Disease Corpus is sourced from the NCBI research page (see data/README.md). The default baseline can be retrained using that corpus:
```powershell
powershell -ExecutionPolicy Bypass -File .\run_all.ps1 -Data ncbi
```
Requires internet. Corpus download and full training were not run in the creation environment; the importer includes offset checks. If it errors, inspect rather than dropping records or claiming benchmark results.

**Optional deep learning (separate environment on D:, large downloads and training; GPU recommended):**
```powershell
$base = "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe"
& $base -m venv .venv-transformer
$tp = ".\.venv-transformer\Scripts\python.exe"
New-Item -ItemType Directory -Force .runtime | Out-Null
$env:TEMP = (Resolve-Path .runtime).Path
$env:TMP = $env:TEMP
$env:HF_HOME = Join-Path $env:TEMP "hf_cache"
& $tp -m pip install --no-cache-dir -r requirements-transformer.txt -r requirements.txt
& $tp -m src.download_ncbi
& $tp -m src.transformer --data ncbi --epochs 3 --batch-size 4
& $tp -m streamlit run app.py --server.port 8505
```
Run each step only after the previous one succeeds. Use appropriate GPU PyTorch wheels if needed; CPU may be slow. Allow several GB of free disk and memory. Optional MLflow: install mlflow in that environment and append `--mlflow` to the transformer command. BiomedBERT is a biomedical transformer pretrained on abstracts and full text: https://huggingface.co/microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext. The training code aligns first subtokens, chunks long documents, chooses the best validation epoch and writes the held-out test metrics, local model and Power BI CSVs. This optional workflow is provided as editable code, not executed here. Large transformer weights are excluded from Git; deploy baseline first, or host the fine-tuned model separately. The local Streamlit inference engine offers BiomedBERT when trained weights exist. No guarantee of clinical utility.

## 4. MLflow, JupyterLab, API (separate terminal)
Retrieve selected interpreter after running launcher:
```powershell
$py = (Get-Content .\.runtime\python_path.txt -Raw).Trim()
& $py -m mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5003
```
Open http://localhost:5003 **after** a tracked training run. Requires MLflow installed. For the notebooks and API:
```powershell
& $py -m jupyterlab --port 8891
# In another terminal:
& $py -m uvicorn api.main:app --port 8005
```
API documentation http://localhost:8005/docs. Existing environments may need these optional tools; use requirements-dev.txt only in a project-local environment with ample disk.

## 5. GitHub and Streamlit
Create an empty GitHub repo named `MedEntityAI`. Review the staged contents before pushing; do not publish private text, secrets or unreviewed research data/artifacts.
```powershell
git init
git add .
git status --short
git commit -m "Project 05 - MedEntityAI disease NER"
git branch -M main
git remote add origin https://github.com/vankudavathharilal-hue/MedEntityAI.git
git push -u origin main
```
If origin already exists, use `git remote set-url origin ...` rather than adding again. At https://share.streamlit.io/ sign in and create an app using the repo, branch main, file app.py, Python 3.12 if offered. The lightweight trained model and CSVs are included. Use the actual live link only after deployment succeeds. The package has not been pushed or deployed here.

## Folder map
```text
data/raw/demo/           Included annotated JSONL splits
data/raw/ncbi/           Optional locally downloaded dataset
data/processed/          BIO token export
notebooks/               01 EDA, 02 baseline, 03 transformer training
src/                     Data, BIO, EDA, models, exact-span evaluation, download
models/                  Trained lightweight model; optional transformer directory
reports/                 Validation and test metrics, predictions/errors
powerbi/                 CSVs, DAX guide, theme
api/                     Optional FastAPI inference
tests/                   Automated pipeline checks
.github/workflows/       Continuous integration
.streamlit/              UI theme
app.py                   Streamlit dashboard
run_all.ps1               Windows launcher
requirements.txt          App dependencies only
requirements-dev.txt      Optional local tools
requirements-transformer.txt  Heavy transformer dependencies
```

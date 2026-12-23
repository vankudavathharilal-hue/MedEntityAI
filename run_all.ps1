param(
    [string]$Python = "",
    [ValidateSet("demo","ncbi")][string]$Data = "demo",
    [switch]$NoTrain,
    [switch]$NoMLflow
)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$runtime = Join-Path $PSScriptRoot ".runtime"
New-Item -ItemType Directory -Force $runtime | Out-Null
$env:TEMP = $runtime
$env:TMP = $runtime
$env:HF_HOME = Join-Path $runtime "hf_cache"
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PIP_NO_CACHE_DIR = "1"
$env:PIP_DISABLE_PIP_VERSION_CHECK = "1"
$required = "import pandas, numpy, sklearn, joblib, streamlit"
$local = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$known = @($Python)
if ($env:VIRTUAL_ENV) { $known += (Join-Path $env:VIRTUAL_ENV "Scripts\python.exe") }
$known += @(
    $local,
    "$env:USERPROFILE\Downloads\BigMart_Complete\BigMart_Complete\.venv\Scripts\python.exe",
    "$env:USERPROFILE\Downloads\Customer_Churn_Complete\Customer_Churn_Complete\.venv\Scripts\python.exe",
    "D:\ChuurnAI-Customer-Retention-Intelligence\.venv\Scripts\python.exe",
    "D:\SupplyChainAI_Complete\.venv\Scripts\python.exe"
)
$py = $null
foreach ($candidate in $known) {
    if ($candidate -and (Test-Path -LiteralPath $candidate)) {
        try {
            & $candidate -c $required 2>$null
            if ($LASTEXITCODE -eq 0) { $py = (Resolve-Path $candidate).Path; break }
        } catch { continue }
    }
}
if (-not $py) {
    $drive = (Get-Item $PSScriptRoot).PSDrive
    if ($drive.Free -lt 3GB) { throw "Extract the project to D: before installing (at least 3 GB free)." }
    $base = "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe"
    if (-not (Test-Path $base)) { throw "Python 3.12 missing. Pass -Python path to your working interpreter." }
    & $base -m venv (Join-Path $PSScriptRoot ".venv")
    if ($LASTEXITCODE -ne 0) { throw "Environment creation failed" }
    $py = $local
    & $py -m pip install --no-cache-dir -r requirements.txt
    if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed" }
}
Write-Host "Using Python: $py" -ForegroundColor Green
Set-Content -Path (Join-Path $runtime "python_path.txt") -Value $py -Encoding UTF8
if (-not $NoTrain) {
    if ($Data -eq "ncbi" -and -not (Test-Path ".\data\raw\ncbi\test.jsonl")) {
        & $py -m src.download_ncbi
        if ($LASTEXITCODE -ne 0) { throw "NCBI import failed" }
    }
    & $py -m src.eda --data $Data
    if ($LASTEXITCODE -ne 0) { throw "EDA failed" }
    $trainArgs = @("-m","src.train","--data",$Data,"--sync-requirements")
    if (-not $NoMLflow) {
        try {
            & $py -c "import mlflow" 2>$null
            if ($LASTEXITCODE -eq 0) { $trainArgs += "--mlflow" }
            else { Write-Warning "MLflow missing; local reports will still be generated." }
        } catch { Write-Warning "MLflow missing; local reports will still be generated." }
    }
    & $py @trainArgs
    if ($LASTEXITCODE -ne 0) { throw "Training failed" }
}
& $py -m unittest discover -s tests -v
if ($LASTEXITCODE -ne 0) { throw "Tests failed" }
Write-Host "PIPELINE COMPLETE. Starting Streamlit on port 8505..." -ForegroundColor Green
& $py -m streamlit run app.py --server.port 8505

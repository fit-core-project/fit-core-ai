$ErrorActionPreference = "Stop"

$AppDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $AppDir

$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"

# food_engine 임베딩 모델 로컬 캐시 경로 (HF_HUB_OFFLINE 환경에서 필수)
if (-not $env:FOOD_EMBEDDING_PATH) {
    $bgeSnapshot = "$env:USERPROFILE\.cache\huggingface\hub\models--dragonkue--BGE-m3-ko\snapshots"
    $latestSnapshot = Get-ChildItem -Path $bgeSnapshot -Directory -ErrorAction SilentlyContinue |
                      Sort-Object Name -Descending | Select-Object -First 1
    if ($latestSnapshot) { $env:FOOD_EMBEDDING_PATH = $latestSnapshot.FullName }
}

# OpenAI is the default even when an old local development .env still selects Ollama.
if (-not $env:LLM_PROVIDER) { $env:LLM_PROVIDER = "openai" }

$VenvPython = Join-Path $AppDir "venv\Scripts\python.exe"
if (Test-Path $VenvPython) {
    $Python = $VenvPython
} else {
    $Python = "python"
}

& $Python -m uvicorn main:app --host 0.0.0.0 --port 8000

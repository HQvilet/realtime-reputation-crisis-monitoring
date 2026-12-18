<#
.SYNOPSIS
    Run end-to-end test on llm_synthetic_posts.jsonl with Docker + NER enabled.

.EXAMPLE
    .\scripts\run_test_synthetic.ps1
    .\scripts\run_test_synthetic.ps1 -ResetDb -Limit 50
    .\scripts\run_test_synthetic.ps1 -InputFile "data/samples/llm_synthetic_posts_vi.jsonl" -ResetDb
#>

param(
    [string]$InputFile = "data/samples/llm_synthetic_posts.jsonl",
    [int]$Limit = 0,
    [switch]$ResetDb,
    [switch]$Build,
    [int]$WaitSparkSeconds = 12
)

$ErrorActionPreference = "Stop"
$RootDir = Split-Path -Parent $PSScriptRoot
Push-Location $RootDir

try {
    $Python = Join-Path $RootDir ".venv\Scripts\python.exe"
    if (-not (Test-Path $Python)) {
        throw "Khong tim thay Python venv tai $Python"
    }
    if (-not (Test-Path $InputFile)) {
        throw "Khong tim thay file du lieu: $InputFile"
    }

    # Force NER enabled for Spark container
    $env:NER_ENABLED = "true"
    if (-not $env:NER_MODEL_NAME) {
        $env:NER_MODEL_NAME = "NlpHUST/ner-vietnamese-electra-base"
    }

    Write-Host "=== [1/4] Khoi dong Docker stack (NER_ENABLED=$($env:NER_ENABLED), NER_MODEL_NAME=$($env:NER_MODEL_NAME)) ===" -ForegroundColor Cyan
    if ($Build) {
        docker compose up -d --build
    } else {
        docker compose up -d
    }
    if ($LASTEXITCODE -ne 0) { throw "docker compose up that bai" }

    if ($ResetDb) {
        Write-Host "=== [2/4] Lam sach cac bang ket qua trong PostgreSQL (giu nguyen brand_registry) ===" -ForegroundColor Yellow
        & $Python -c "import psycopg2; from src.config.settings import settings; conn = psycopg2.connect(host='localhost', port=settings.postgres_port, dbname=settings.postgres_db, user=settings.postgres_user, password=settings.postgres_password); conn.autocommit = True; cur = conn.cursor(); cur.execute('TRUNCATE TABLE alerts, brand_metrics, engagement_snapshots, posts_scored, post_entities, raw_posts RESTART IDENTITY CASCADE'); conn.close(); print('OK: Da xoa du lieu cu trong DB')"
        if ($LASTEXITCODE -ne 0) { throw "Truncate PostgreSQL that bai" }
    } else {
        Write-Host "=== [2/4] Giu nguyen du lieu DB hien co (them -ResetDb neu muon xoa sach) ===" -ForegroundColor DarkGray
    }

    Write-Host "=== [3/4] Cho Spark Streaming san sang ($WaitSparkSeconds giay)... ===" -ForegroundColor Cyan
    Start-Sleep -Seconds $WaitSparkSeconds

    Write-Host "=== [4/4] Day du lieu tu $InputFile vao Kafka (raw_mentions) ===" -ForegroundColor Green
    $pyArgs = @("scripts/run_ingestion_jsonl.py", "--input", $InputFile, "--reset-offset")
    if ($Limit -gt 0) {
        $pyArgs += @("--limit", "$Limit")
    }
    & $Python @pyArgs
    if ($LASTEXITCODE -ne 0) { throw "Ingestion that bai" }

    Write-Host ""
    Write-Host "Hoan tat day du lieu! Cac lenh theo doi nhanh:" -ForegroundColor Green
    Write-Host "  - Log Spark  : docker compose logs -f spark"
    Write-Host "  - Kiem tra DB: .\.venv\Scripts\python.exe scripts/check_pipeline_status.py"
    Write-Host "  - Dashboard  : http://localhost:8501"
    Write-Host "  - Kafka UI   : http://localhost:8080"
}
finally {
    Pop-Location
}

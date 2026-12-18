<#
.SYNOPSIS
    Run live ingestion on Apify Facebook Actor with Docker + NER enabled.

.EXAMPLE
    .\scripts\run_live_apify_facebook.ps1
    .\scripts\run_live_apify_facebook.ps1 -Once
    .\scripts\run_live_apify_facebook.ps1 -Once -ResetDb
#>

param(
    [string]$ConfigFile = "configs/ingestion_sources.json",
    [switch]$Once,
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
    if (-not (Test-Path $ConfigFile)) {
        throw "Khong tim thay file cau hinh Apify: $ConfigFile"
    }

    # Kiem tra nhanh APIFY token trong .env hoac bien moi truong
    $hasToken = ($env:APIFY_API_TOKEN -and $env:APIFY_API_TOKEN.Trim() -ne "") -or ($env:APIFY_API_TOKENS -and $env:APIFY_API_TOKENS.Trim() -ne "")
    if (-not $hasToken -and (Test-Path ".env")) {
        $tokenMatch = Select-String -Path ".env" -Pattern "^APIFY_API_TOKENS?=.+" -ErrorAction SilentlyContinue
        if ($tokenMatch) { $hasToken = $true }
    }
    if (-not $hasToken) {
        throw "Chua cau hinh APIFY_API_TOKEN hoac APIFY_API_TOKENS trong .env!"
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

    $modeLabel = if ($Once) { "1 vong (--once)" } else { "tuan tu lien tuc (Ctrl+C de dung)" }
    Write-Host "=== [4/4] Chay live Apify Facebook Actor ($modeLabel) voi $ConfigFile ===" -ForegroundColor Green
    Write-Host "  - Dashboard : http://localhost:8501"
    Write-Host "  - Kafka UI  : http://localhost:8080"
    Write-Host "  - Log Spark : docker compose logs -f spark"
    Write-Host ""

    $pyArgs = @("scripts/run_ingestion_live.py", "--config", $ConfigFile)
    if ($Once) {
        $pyArgs += "--once"
    }
    & $Python @pyArgs
}
finally {
    Pop-Location
}

param(
    [int]$MaxSteps = 4000,
    [double]$TargetMb = 80,
    [int]$EvalEvery = 100,
    [int]$SaveEvery = 200
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$env:PYTHONUNBUFFERED = "1"

$trainBin = Join-Path $PSScriptRoot "data_v2\train.bin"
$minBytes = [long]($TargetMb * 0.7 * 1MB)
if (-not (Test-Path $trainBin) -or (Get-Item $trainBin).Length -lt $minBytes) {
    Write-Host "[1/3] Preparing ${TargetMb} MB diverse Wikipedia + Code + Multilingual UTF-8 corpus..." -ForegroundColor Cyan
    .\.venv\Scripts\python.exe -m src.prepare_data --target-mb $TargetMb --out-dir data_v2
} else {
    Write-Host "[1/3] Reusing existing data_v2/train.bin corpus ($([math]::Round((Get-Item $trainBin).Length / 1MB, 1)) MB)." -ForegroundColor Green
}

Write-Host "[2/3] Training DSRT-HNet-0.025B V5 Compressor on GTX 1650 up to $MaxSteps steps (Ctrl+C saves safely)..." -ForegroundColor Cyan
.\.venv\Scripts\python.exe -m src.train `
    --data-dir data_v2 `
    --out-dir runs/hnet_v5_pro `
    --seq-len 512 `
    --micro-batch 4 `
    --grad-accum 8 `
    --max-steps $MaxSteps `
    --eval-every $EvalEvery `
    --save-every $SaveEvery `
    --boundary-align-weight 0.30

Write-Host "[3/3] Exporting quantized INT8 ONNX models to ../web/public/models..." -ForegroundColor Cyan
.\.venv\Scripts\python.exe -m src.export_onnx `
    --checkpoint-dir runs/hnet_v5_pro `
    --web-models-dir ../web/public/models `
    --golden-vectors ../fixtures/golden_vectors.json

Write-Host "Done! Updated INT8 ONNX weights are ready in web/public/models/." -ForegroundColor Green

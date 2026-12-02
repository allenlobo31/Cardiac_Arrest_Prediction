Write-Host "===================================================" -ForegroundColor Cyan
Write-Host "Compiling LaTeX Major Project Report with Tectonic..." -ForegroundColor Cyan
Write-Host "===================================================" -ForegroundColor Cyan

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $scriptDir

$compiler = "$scriptDir\.bin\tectonic.exe"
if (-not (Test-Path $compiler)) {
    $compiler = "tectonic"
}

try {
    & $compiler main.tex
    if ($LASTEXITCODE -eq 0) {
        Copy-Item -Path "main.pdf" -Destination "final_report.pdf" -Force
        Write-Host "`nCompilation Successful! Generated final_report.pdf" -ForegroundColor Green
        Write-Host "Opening PDF preview..." -ForegroundColor Yellow
        Start-Process "final_report.pdf"
    } else {
        Write-Host "`nCompilation failed with exit code $LASTEXITCODE" -ForegroundColor Red
    }
} catch {
    Write-Host "Error running compiler: $_" -ForegroundColor Red
}

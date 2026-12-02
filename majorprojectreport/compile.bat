@echo off
echo ===================================================
echo Compiling LaTeX Major Project Report with Tectonic...
echo ===================================================
cd /d "%~dp0"
if exist ".bin\tectonic.exe" (
    ".bin\tectonic.exe" main.tex
) else (
    where tectonic >nul 2>nul
    if %ERRORLEVEL% equ 0 (
        tectonic main.tex
    ) else (
        echo Error: Tectonic compiler not found.
        pause
        exit /b 1
    )
)

if %ERRORLEVEL% equ 0 (
    echo.
    echo Compilation successful! Generating final_report.pdf...
    copy /y main.pdf final_report.pdf >nul
    echo Done! Opening PDF preview...
    start "" final_report.pdf
) else (
    echo.
    echo Compilation failed! Please check error messages above.
    pause
)

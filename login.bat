@echo off
REM LiveActionAOV - the Hugging Face login that SAM 3 needs, once per machine.
REM Double-click this file. The window stays open so you can read the result.
REM Run it again at any time: it then checks the login you have.

cd /d "%~dp0"

echo ======================================================================
echo  LiveActionAOV - Hugging Face login
echo ======================================================================
echo.

if not exist ".venv\Scripts\liveaov.exe" (
    echo [ERROR] LiveActionAOV is not installed in this folder yet:
    echo         "%CD%"
    echo         Double-click install.bat first, then this file again.
    echo.
    pause
    exit /b 1
)
where uv >nul 2>&1
if errorlevel 1 (
    echo [ERROR] uv is not installed or not on PATH.
    echo         Run install.bat first, or install uv manually:
    echo         https://docs.astral.sh/uv/getting-started/installation/
    echo.
    pause
    exit /b 1
)

REM --extra all: keeps the installed extras, like launch.bat.
uv run --extra all liveaov login %*
set EXITCODE=%ERRORLEVEL%

echo.
if not "%EXITCODE%"=="0" echo [ERROR] The login did not work. The reason is in the line above.
if not "%EXITCODE%"=="0" echo.
pause
exit /b %EXITCODE%

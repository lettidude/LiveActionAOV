@echo off
REM LiveActionAOV — pull the latest code + re-sync dependencies.
REM Idempotent: if nothing changed, it's a no-op.

cd /d "%~dp0"

echo ======================================================================
echo  LiveActionAOV  -  update
echo ======================================================================
echo.

where uv >nul 2>&1
if errorlevel 1 (
    echo [ERROR] uv is not installed or not on PATH.
    echo         Run install.bat first.
    pause
    exit /b 1
)

echo  Fetching latest from origin...
git pull origin main
if errorlevel 1 (
    setlocal
    call :windows_certificates
    if not errorlevel 1 git pull origin main
    if errorlevel 1 (
        call :why "git pull failed. If you have local commits, push or stash them first."
        pause
        exit /b 1
    )
)
REM `git pull` replaces this file while it runs, and cmd.exe goes on reading the
REM new one from the same position: keep every line above this one as it is.
echo.

echo  Re-syncing dependencies (no-op if pyproject is unchanged)...
uv sync --extra all
if errorlevel 1 (
    setlocal
    call :windows_certificates
    if not errorlevel 1 uv sync --extra all
    if errorlevel 1 (
        call :why "uv sync failed. See the output above for details."
        pause
        exit /b 1
    )
)

REM Locally built / downloaded wheels (wheels\*.whl, e.g. gsplat for the
REM Gaussian splat pass) are not on PyPI for this torch/CUDA, so `uv sync`
REM would remove them. Re-install them after every sync.
for %%W in ("%~dp0wheels\*.whl") do (
    echo  Re-installing local wheel %%~nxW
    uv pip install --no-deps "%%W"
)
echo.

echo ----------------------------------------------------------------------
echo  [OK] LiveActionAOV is up to date.
echo ----------------------------------------------------------------------
echo.
pause
exit /b 0

:windows_certificates
REM An antivirus or a company proxy can sign secure connections again with its
REM own certificate. Windows trusts it; git and uv keep their own lists and may
REM not. When that is the reason, let both ask Windows instead, in this window
REM only. The check stays on. Returns 0 = switched, try again; 1 = other reason.
if defined LAOV_WINDOWS_CERTS exit /b 1
call :connection_check
if not "%CONNECTION%"=="certificate" exit /b 1
echo.
echo  This connection is not trusted. Trying once more with the certificates of Windows...
set "LAOV_WINDOWS_CERTS=1"
set "UV_SYSTEM_CERTS=1"
set "UV_NATIVE_TLS=1"
if not defined GIT_CONFIG_COUNT set "GIT_CONFIG_COUNT=0"
set "GIT_CONFIG_KEY_%GIT_CONFIG_COUNT%=http.sslBackend"
set "GIT_CONFIG_VALUE_%GIT_CONFIG_COUNT%=schannel"
set /a GIT_CONFIG_COUNT+=1
exit /b 0

:connection_check
REM Asks once with git and once with uv; nothing gets installed.
set "CONNECTION=no git"
where git >nul 2>&1
if errorlevel 1 exit /b 0
set "CONNECTION=ok"
set "CHECK_LOG=%TEMP%\laov_connection_check.txt"
git -C "%TEMP%" ls-remote https://github.com/lettidude/LiveActionAOV HEAD >nul 2>"%CHECK_LOG%"
if errorlevel 1 findstr /i "certificate schannel:" "%CHECK_LOG%" >nul && set "CONNECTION=certificate"
if "%CONNECTION%"=="ok" (
    uv pip install --dry-run --no-deps --no-cache --target "%TEMP%\laov_connection_check" pip >nul 2>"%CHECK_LOG%"
    if errorlevel 1 findstr /i /c:"peer certificate" "%CHECK_LOG%" >nul && set "CONNECTION=certificate"
    rmdir "%TEMP%\laov_connection_check" >nul 2>&1
)
del "%CHECK_LOG%" >nul 2>&1
exit /b 0

:why
call :connection_check
echo.
if "%CONNECTION%"=="no git" (
    echo [ERROR] Git is not installed. Get Git for Windows, open a new window and try again:
    echo         https://git-scm.com/download/win
    exit /b 0
)
if "%CONNECTION%"=="certificate" (
    echo [ERROR] An antivirus or a company proxy signs this connection with its own certificate.
    echo         See "Antivirus or company proxy" in docs\install.md.
    exit /b 0
)
echo [ERROR] %~1
exit /b 0

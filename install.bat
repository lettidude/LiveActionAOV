@echo off
setlocal enabledelayedexpansion

REM LiveActionAOV — Windows installation script.
REM
REM Why we resolve `uv` as an absolute path: the official installer drops
REM uv.exe at %USERPROFILE%\.local\bin and updates the user PATH in the
REM registry, but those changes don't take effect for the current cmd.exe
REM session. Inside a parenthesized `if` block, `set "PATH=...;%PATH%"`
REM ALSO behaves unreliably because `%PATH%` is expanded at parse time —
REM seen in the wild on a fresh Windows 11 install where uv installed
REM cleanly but `'uv' is not recognized` triggered on the next command.
REM Calling `%UV_EXE%` directly sidesteps the entire PATH dance.

set LOG_FILE=install.log
echo. > %LOG_FILE%

call :log "LiveActionAOV installer started"

REM 0. Git: two of the dependencies come straight from their git repository
where git >nul 2>&1
if errorlevel 1 (
    call :fail "Git is not installed" "Get Git for Windows from https://git-scm.com/download/win, open a new window and run install.bat again"
    exit /b 1
)

REM 1. Check / install uv
set "UV_EXE=uv"
where uv >nul 2>&1
if errorlevel 1 (
    call :log "uv not found, installing..."
    powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex" >> %LOG_FILE% 2>&1
    if errorlevel 1 (
        call :fail "Failed to install uv" "Install manually: https://docs.astral.sh/uv/getting-started/installation/"
        exit /b 1
    )
    REM Use the absolute path the installer wrote to. PATH won't reflect
    REM the install until a new shell starts, but we don't need PATH —
    REM we have the explicit location.
    set "UV_EXE=%USERPROFILE%\.local\bin\uv.exe"
    if not exist "!UV_EXE!" (
        call :fail "uv installer reported success but %USERPROFILE%\.local\bin\uv.exe is missing" "Re-run the installer or install uv manually: https://docs.astral.sh/uv/getting-started/installation/"
        exit /b 1
    )
)

REM Validate uv actually responds — empty/failed --version was previously
REM logged as `[OK] uv:` with nothing after it, hiding the real problem.
set UV_VERSION=
for /f "tokens=*" %%V in ('"%UV_EXE%" --version 2^>nul') do set UV_VERSION=%%V
if "!UV_VERSION!"=="" (
    call :fail "uv is installed but '%UV_EXE% --version' returned no output" "Try opening a new terminal and re-running install.bat. If the issue persists, install uv manually: https://docs.astral.sh/uv/getting-started/installation/"
    exit /b 1
)
call :log "[OK] uv: !UV_VERSION!"

REM 2. Check NVIDIA driver
where nvidia-smi >nul 2>&1
if errorlevel 1 (
    call :log "[WARN] nvidia-smi not found. GPU passes will not run."
    call :log "        If you have an NVIDIA GPU, install drivers from https://www.nvidia.com/Download/index.aspx"
) else (
    call :probe_driver
    call :probe_cards
)

REM 3. Provision Python 3.11
set "STEP_LOG=%LOG_FILE%"
"%UV_EXE%" python install 3.11 >> %LOG_FILE% 2>&1
if errorlevel 1 call :again_with_windows_certificates python install 3.11
if errorlevel 1 (
    call :step_failed "Failed to provision Python 3.11" "Check network connectivity and disk space. The reason is in %LOG_FILE%"
    exit /b 1
)
call :log "[OK] Python 3.11 provisioned"

REM 4. Sync dependencies. `[tool.uv.sources]` in pyproject pins torch
REM    + torchvision to the pytorch-cu124 index on Windows/Linux, so
REM    this call pulls the CUDA build deterministically - no separate
REM    reinstall step needed, no risk of a future `uv sync` silently
REM    downgrading to the CPU wheel.
REM    `--python 3.11` is explicit belt-and-suspenders alongside the
REM    `.python-version` pin: never build the venv against a newer system
REM    Python (3.13+) that NumPy <2.0 doesn't support.
call :log "Installing dependencies. The first time this downloads about 3.5 GB and can take"
call :log "10 minutes or more. Nothing moves here meanwhile, that is normal."
set "STEP_LOG=%LOG_FILE%"
"%UV_EXE%" sync --python 3.11 --extra dev --extra all >> %LOG_FILE% 2>&1
if errorlevel 1 call :again_with_windows_certificates sync --python 3.11 --extra dev --extra all
if errorlevel 1 (
    call :step_failed "uv sync failed" "See %LOG_FILE% for details. Common causes: network issues, incompatible torch wheel"
    exit /b 1
)
call :log "[OK] Dependencies installed"

REM 4b. Local wheels (wheels\*.whl - e.g. gsplat for the Gaussian splat
REM     pass; see docs\gaussian_splat.md). Optional: none present = skip.
for %%W in ("%~dp0wheels\*.whl") do (
    "%UV_EXE%" pip install --no-deps "%%W" >> %LOG_FILE% 2>&1
    call :log "[OK] Local wheel installed: %%~nxW"
)

REM 5. Verify CUDA is actually available. Missing driver or a
REM    mismatched wheel surface here as a loud warning rather than
REM    silently breaking the first submit.
if defined DRIVER_VER (
    "%UV_EXE%" run python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" >> %LOG_FILE% 2>&1
    if errorlevel 1 (
        call :log "[WARN] torch.cuda.is_available() is False despite NVIDIA driver present."
        call :log "       Check nvidia-smi output; try re-running after a reboot."
    ) else (
        call :log "[OK] torch.cuda.is_available() confirmed"
    )
) else (
    call :log "[WARN] No NVIDIA driver detected - neural passes will refuse to run."
    call :log "       Install drivers then re-run this script."
)

REM 6. Smoke test
"%UV_EXE%" run liveaov --version >> %LOG_FILE% 2>&1
if errorlevel 1 (
    call :fail "Smoke test failed" "See %LOG_FILE%"
    exit /b 1
)
set VERSION_OUTPUT=
for /f "tokens=*" %%O in ('"%UV_EXE%" run liveaov --version 2^>nul') do if not defined VERSION_OUTPUT set "VERSION_OUTPUT=%%O"
call :log "[OK] Smoke test: !VERSION_OUTPUT!"

call :log ""
call :log "[OK] Installation complete."
call :log ""
call :log "Once per machine: double-click login.bat (the Hugging Face login SAM 3 needs)"
call :log "Start the app: double-click launch.bat"
call :log "For the commands, open a new window in this folder first:"
call :log "  uv run liveaov --help"
call :log "  uv run liveaov doctor"
echo.
pause
exit /b 0

:probe_driver
REM Probe the NVIDIA driver version with three fallbacks. Some old/stripped
REM driver installs reject `noheader`/`nounits` and `nvidia-smi` writes the
REM rejection text to stdout — which would then be captured into DRIVER_VER
REM and logged as a successful "[OK]" line. Each tier validates errorlevel
REM AND that the captured string doesn't start with "ERROR".
REM
REM Tier 1: modern format (driver_version, no header, no units)
set DRIVER_VER=
for /f "tokens=*" %%D in ('nvidia-smi --query-gpu=driver_version --format=csv,noheader,nounits 2^>nul') do (
    if not defined DRIVER_VER set DRIVER_VER=%%D
)
call :_validate_driver_var
if defined DRIVER_VER (
    call :log "[OK] NVIDIA driver: !DRIVER_VER!"
    goto :eof
)

REM Tier 2: just `--format=csv` (some drivers reject `noheader`); skip the
REM first line which is the "driver_version" header row.
set _drv_line=0
for /f "tokens=*" %%D in ('nvidia-smi --query-gpu=driver_version --format=csv 2^>nul') do (
    set /a _drv_line+=1
    if !_drv_line! GEQ 2 if not defined DRIVER_VER set DRIVER_VER=%%D
)
call :_validate_driver_var
if defined DRIVER_VER (
    call :log "[OK] NVIDIA driver: !DRIVER_VER!"
    goto :eof
)

REM Tier 3: bare `nvidia-smi` — driver is clearly there (the `where` check
REM passed), we just can't pull a clean version string. Don't fail; mark
REM unknown so step 5's CUDA self-test still runs.
set "DRIVER_VER=unknown"
call :log "[OK] NVIDIA driver detected (version probe returned unexpected output; see %LOG_FILE%)"
nvidia-smi >> %LOG_FILE% 2>&1
goto :eof

:probe_cards
REM Name and memory of each card. The note is only a note: the install goes on.
set BIG_CARD=
set CARD_READ=
for /f "tokens=1,2 delims=," %%A in ('nvidia-smi --query-gpu^=name^,memory.total --format^=csv^,noheader^,nounits 2^>nul') do (
    set "CARD_MB=%%B"
    set "CARD_MB=!CARD_MB: =!"
    set "NOT_DIGITS=x!CARD_MB!"
    for /l %%d in (0,1,9) do set "NOT_DIGITS=!NOT_DIGITS:%%d=!"
    if defined CARD_MB if "!NOT_DIGITS!"=="x" (
        set CARD_READ=1
        set /a "CARD_GB=(CARD_MB+512)/1024"
        call :log "[OK] Graphics card: %%A, !CARD_GB! GB"
        if !CARD_MB! GEQ 15000 set BIG_CARD=1
    )
)
if defined CARD_READ if not defined BIG_CARD (
    call :log "[NOTE] The README asks for a card with 16 GB. On this one some models can be slow or"
    call :log "       not fit. The install goes on."
)
goto :eof

:_validate_driver_var
REM If DRIVER_VER got polluted with an error string ("ERROR: ...") or is
REM empty, clear it so the caller falls through to the next tier.
if not defined DRIVER_VER goto :eof
echo !DRIVER_VER! | findstr /b /i "ERROR" >nul && set DRIVER_VER=
if defined DRIVER_VER (
    REM Reject anything with non-numeric leading char (real driver versions
    REM look like `560.94` or `551.86`).
    echo !DRIVER_VER! | findstr /r "^[0-9]" >nul || set DRIVER_VER=
)
goto :eof

:again_with_windows_certificates
REM Runs the uv command in %* once more, when a certificate stopped it. An
REM antivirus or a company proxy can sign secure connections again with its own
REM certificate. Windows trusts it; git and uv keep their own lists and may not.
REM Let both ask Windows instead, for this script only. The check stays on.
findstr /i /c:"SSL certificate" /c:"issuer certificate" /c:"peer certificate" %LOG_FILE% >nul
if errorlevel 1 exit /b 1
call :log "This connection is not trusted. Trying once more with the certificates of Windows..."
if not defined WINDOWS_CERTS (
    set "WINDOWS_CERTS=1"
    set "UV_SYSTEM_CERTS=1"
    set "UV_NATIVE_TLS=1"
    call :git_windows_certificates
)
set "STEP_LOG=%TEMP%\laov_install_retry.log"
"%UV_EXE%" %* > "%STEP_LOG%" 2>&1
set STEP_RESULT=%errorlevel%
type "%STEP_LOG%" >> %LOG_FILE%
exit /b %STEP_RESULT%

:git_windows_certificates
if not defined GIT_CONFIG_COUNT set "GIT_CONFIG_COUNT=0"
set "GIT_CONFIG_KEY_%GIT_CONFIG_COUNT%=http.sslBackend"
set "GIT_CONFIG_VALUE_%GIT_CONFIG_COUNT%=schannel"
set /a GIT_CONFIG_COUNT+=1
exit /b 0

:step_failed
findstr /i /c:"SSL certificate" /c:"issuer certificate" /c:"peer certificate" /c:"schannel:" "%STEP_LOG%" >nul
if errorlevel 1 (
    call :fail "%~1" "%~2"
) else (
    call :fail "An antivirus or a company proxy signs this connection with its own certificate" "See 'Antivirus or company proxy' in docs\install.md. The full message is in %LOG_FILE%"
)
goto :eof

:log
set TS=%date% %time%
echo [%TS%] %~1
echo [%TS%] %~1 >> %LOG_FILE%
goto :eof

:fail
call :log "[FAIL] %~1"
if not "%~2"=="" call :log "        Hint: %~2"
call :log "Install incomplete. See %LOG_FILE% for full details."
REM Every failed step ends here: keep a double-clicked window open to read why.
echo.
pause
goto :eof

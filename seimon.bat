@echo off
setlocal
set "ROOT=%~dp0"
set "PROJECT_DIR=%ROOT:~0,-1%"
cd /d "%PROJECT_DIR%" || exit /b 1

set "UV_EXE="
for /f "delims=" %%I in ('where uv 2^>nul') do if not defined UV_EXE set "UV_EXE=%%I"
if not defined UV_EXE (
    echo [seimon] Error: "uv" was not found in PATH.
    echo Install uv 0.8.0+ from https://docs.astral.sh/uv/ and try again.
    pause
    exit /b 1
)

if "%~1"=="" goto :launch_gui
if exist "%~1\NUL" goto :launch_gui_with_dir

"%UV_EXE%" run --project "%PROJECT_DIR%" python -m seimon %*
exit /b %errorlevel%

:launch_gui
set "GUI_TARGET="
goto :ensure_env

:launch_gui_with_dir
set "GUI_TARGET=%~1"

:ensure_env
set "PYTHONW=%PROJECT_DIR%\.venv\Scripts\pythonw.exe"
if not exist "%PYTHONW%" (
    echo [seimon] Setting up Python environment via uv ^(first run only^)...
    "%UV_EXE%" sync --project "%PROJECT_DIR%"
    if errorlevel 1 (
        echo [seimon] Setup failed. Check the error output above.
        pause
        exit /b 1
    )
)

if exist "%PYTHONW%" (
    if defined GUI_TARGET (
        start "" /D "%PROJECT_DIR%" "%PYTHONW%" -m seimon gui "%GUI_TARGET%"
    ) else (
        start "" /D "%PROJECT_DIR%" "%PYTHONW%" -m seimon
    )
    exit /b 0
)

if defined GUI_TARGET (
    "%UV_EXE%" run --project "%PROJECT_DIR%" python -m seimon gui "%GUI_TARGET%"
) else (
    "%UV_EXE%" run --project "%PROJECT_DIR%" python -m seimon
)
exit /b %errorlevel%

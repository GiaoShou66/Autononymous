@echo off
REM Start the agent's terminal UI (cli.py).
REM
REM   start_cli.bat                    work on the folder you ran this from
REM   start_cli.bat -C C:\my\project   any cli.py options are passed through
REM
REM First run creates .venv and installs requirements.txt.

setlocal
set "CALLER_DIR=%CD%"
REM Set up in this folder; run the agent from the caller's folder so relative
REM paths in config.yaml (e.g. the filesystem MCP server's ".") mean the project.
pushd "%~dp0"
set "PYTHONUTF8=1"

if not exist ".venv\Scripts\python.exe" (
    echo Creating virtual environment in .venv ...
    where py >nul 2>nul
    if not errorlevel 1 (
        py -3 -m venv .venv
    ) else (
        python -m venv .venv
    )
    if not exist ".venv\Scripts\python.exe" (
        echo Could not create .venv. Install Python 3 from https://www.python.org/ and try again.
        goto :fail
    )
)
set "PY=%~dp0.venv\Scripts\python.exe"

"%PY%" -c "import typer, rich, prompt_toolkit, yaml, requests" >nul 2>nul
if errorlevel 1 (
    echo Installing dependencies ...
    "%PY%" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo Installing dependencies failed.
        goto :fail
    )
)

popd

REM No arguments and started from another folder: work on that folder.
if "%~1"=="" if /i not "%CALLER_DIR%\"=="%~dp0" (
    "%PY%" "%~dp0cli.py" --project-path "%CALLER_DIR%"
    goto :done
)
"%PY%" "%~dp0cli.py" %*

:done
if errorlevel 1 (
    echo.
    echo The agent exited with an error.
    pause
)
endlocal
exit /b %errorlevel%

:fail
pause
endlocal
exit /b 1

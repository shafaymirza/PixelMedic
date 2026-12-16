@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" goto run
echo First-time setup: installing packages. This takes a few minutes...
py -3 -m venv .venv
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto failed
:run
".venv\Scripts\python.exe" main.py %*
if errorlevel 1 pause
exit /b
:failed
echo Setup failed. Install Python 3.12 from python.org, delete the .venv folder and try again.
pause

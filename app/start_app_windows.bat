@echo off
REM Double-click to start PTB Risk Assist (keep this file inside the ptb_desktop folder)
cd /d "%~dp0"
if exist venv\Scripts\activate.bat (call venv\Scripts\activate.bat) else if exist .venv\Scripts\activate.bat (call .venv\Scripts\activate.bat) else (call conda activate ptb)
python main.py
if errorlevel 1 pause

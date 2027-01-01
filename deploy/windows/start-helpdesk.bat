@echo off
rem Starts the API and bot in background windows, logging to
rem server.log / bot.log in the repo dir. Used by the scheduled
rem task from install-services.ps1 (run it at boot).
cd /d "%~dp0..\.."
start "helpdesk-api" /min cmd /c "python -m uvicorn api.app:app --host 127.0.0.1 --port 8300 >> server.log 2>&1"
start "helpdesk-bot" /min cmd /c "python -u bot.py >> bot.log 2>&1"

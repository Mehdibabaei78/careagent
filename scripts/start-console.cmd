@echo off
setlocal
cd /d "%~dp0.."
if not exist ".venv\Scripts\careagent.exe" (
  echo Virtual environment not found. Run the setup steps in README.md first.
  exit /b 1
)
set PYTHONUTF8=1
".venv\Scripts\careagent.exe" serve --host 127.0.0.1 --port 8765 %*

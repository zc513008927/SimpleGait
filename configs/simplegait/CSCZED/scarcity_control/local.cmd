@echo off
setlocal
set "PYTHONUTF8=1"
python "%~dp0run_control.py" %*
exit /b %ERRORLEVEL%

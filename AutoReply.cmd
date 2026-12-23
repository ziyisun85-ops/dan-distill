@echo off
setlocal
set OPENBLAS_NUM_THREADS=1
set OMP_NUM_THREADS=1
set MKL_NUM_THREADS=1
cd /d "%~dp0" || exit /b 1
if /i "%~1"=="--test" (
    ".venv\Scripts\python.exe" -I -X utf8 test_auto_reply.py
    exit /b %errorlevel%
)
".venv\Scripts\python.exe" -I -X utf8 wechat_auto_reply.py %*
if errorlevel 1 (
    pause
    exit /b 1
)
exit /b 0

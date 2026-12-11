@echo off
rem Starts (or resumes) pre-training of the 150M model on the RTX 3050 config.
rem
rem Training runs WITHOUT a console window on purpose: closing a console window kills it
rem instantly (Intel MKL aborts the process on window-CLOSE, so no checkpoint is saved).
rem   progress:  checkpoints\rtx3050_150m\train_log.jsonl
rem   output:    data\logs\train150m.log
rem   stop:      stop_training.cmd   (saves a checkpoint, then exits)
rem Running this again continues from the latest checkpoint.
rem
rem The finished 110M run lives in checkpoints\rtx3050 and is not touched here.
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
set PYTHONWARNINGS=ignore
if not exist data\logs mkdir data\logs
del /q checkpoints\rtx3050_150m\STOP 2>nul

tasklist /fi "imagename eq python.exe" /v /fo list 2>nul | find /i "train.py" >nul
if not errorlevel 1 (
  echo Training already runs. Nothing started.
  ping -n 4 127.0.0.1 >nul
  exit /b 1
)

if exist data\logs\train150m.log move /y data\logs\train150m.log data\logs\train150m_prev.log >nul

powershell -NoProfile -WindowStyle Hidden -Command ^
  "Start-Process -FilePath '%~dp0..\.venv\Scripts\python.exe'" ^
  " -ArgumentList '-u','train.py','--config','configs\rtx3050_150m.json'" ^
  " -WorkingDirectory '%~dp0.'" ^
  " -WindowStyle Hidden" ^
  " -RedirectStandardOutput '%~dp0data\logs\train150m.log'" ^
  " -RedirectStandardError '%~dp0data\logs\train150m.err'"

echo Training started in the background (no window).
echo   progress: checkpoints\rtx3050_150m\train_log.jsonl
echo   output:   data\logs\train150m.log
echo   stop:     stop_training.cmd
ping -n 6 127.0.0.1 >nul

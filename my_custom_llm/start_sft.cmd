@echo off
cd /d "%~dp0"
set VER=%1
if "%VER%"=="" set VER=v4
set PYTHONIOENCODING=utf-8
set PYTHONWARNINGS=ignore
if not exist data\logs mkdir data\logs
del /q checkpoints\sft_150m_%VER%\STOP 2>nul

if not exist data\sft_%VER%\train.jsonl (
  echo data\sft_%VER%\train.jsonl missing. Build it with data\prepare_sft.py first.
  ping -n 4 127.0.0.1 >nul
  exit /b 1
)

tasklist /fi "imagename eq python.exe" /v /fo list 2>nul | find /i "train.py" >nul
if not errorlevel 1 (
  echo Pre-training still runs. Stop it first, the GPU has no room for both.
  ping -n 4 127.0.0.1 >nul
  exit /b 1
)

tasklist /fi "imagename eq python.exe" /v /fo list 2>nul | find /i "sft.py" >nul
if not errorlevel 1 (
  echo SFT already runs. Nothing started.
  ping -n 4 127.0.0.1 >nul
  exit /b 1
)

if exist data\logs\sft150m_%VER%.log move /y data\logs\sft150m_%VER%.log data\logs\sft150m_%VER%_prev.log >nul

powershell -NoProfile -WindowStyle Hidden -Command ^
  "Start-Process -FilePath '%~dp0..\.venv\Scripts\python.exe'" ^
  " -ArgumentList '-u','sft.py','--base','checkpoints\rtx3050_150m\best.pt','--data-dir','data\sft_%VER%','--out-dir','checkpoints\sft_150m_%VER%','--epochs','2','--eval-every','100'" ^
  " -WorkingDirectory '%~dp0.'" ^
  " -WindowStyle Hidden" ^
  " -RedirectStandardOutput '%~dp0data\logs\sft150m_%VER%.log'" ^
  " -RedirectStandardError '%~dp0data\logs\sft150m_%VER%.err'"

echo SFT %VER% started in the background (no window).
echo   progress: data\logs\sft150m_%VER%.log
echo   result:   checkpoints\sft_150m_%VER%\best.pt
echo   stop:     stop_sft.cmd %VER%
ping -n 6 127.0.0.1 >nul

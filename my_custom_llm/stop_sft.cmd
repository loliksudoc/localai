@echo off
cd /d "%~dp0"
set VER=%1
if "%VER%"=="" set VER=v4
if not exist checkpoints\sft_150m_%VER% mkdir checkpoints\sft_150m_%VER%
echo stop > checkpoints\sft_150m_%VER%\STOP
echo Stop requested. SFT exits within a few seconds.
echo checkpoints\sft_150m_%VER%\best.pt keeps the lowest-validation epoch so far.
ping -n 5 127.0.0.1 >nul

@echo off
rem Graceful stop: train.py notices this file, saves a checkpoint and exits.
cd /d "%~dp0"
if not exist checkpoints\rtx3050_150m mkdir checkpoints\rtx3050_150m
echo stop > checkpoints\rtx3050_150m\STOP
echo Stop requested. Training saves a checkpoint and exits within a few minutes.
echo (Checked once per optimizer step, ~22 seconds.)
ping -n 5 127.0.0.1 >nul

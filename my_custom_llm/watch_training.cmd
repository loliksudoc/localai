@echo off
rem Live view of the training log. Read-only: closing this window does NOT affect training.
rem To stop training use stop_training.cmd.
cd /d "%~dp0"
title my_custom_llm - training log (safe to close, does not stop training)
echo ================================================================
echo  Live training log. Closing this window does NOT stop training.
echo  To stop training: stop_training.cmd
echo ================================================================
echo.
powershell -NoProfile -Command "Get-Content -Path 'data\logs\train150m.log' -Tail 25 -Wait"

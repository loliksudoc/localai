@echo off
cd /d "%~dp0"
taskkill /f /fi "imagename eq python.exe" /fi "windowtitle eq *article_scraper*" >nul 2>&1
powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { $_.CommandLine -like '*article_scraper*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }"
echo Scrape stopped. Collected records stay in data\raw\articles.jsonl.
ping -n 4 127.0.0.1 >nul

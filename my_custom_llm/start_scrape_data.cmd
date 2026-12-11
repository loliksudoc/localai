@echo off
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
set PYTHONWARNINGS=ignore
if not exist data\logs mkdir data\logs

tasklist /fi "imagename eq python.exe" /v /fo list 2>nul | find /i "article_scraper" >nul
if not errorlevel 1 (
  echo Scrape already runs. Nothing started.
  ping -n 4 127.0.0.1 >nul
  exit /b 1
)

if exist data\logs\scrape_howto.log move /y data\logs\scrape_howto.log data\logs\scrape_howto_prev.log >nul
if exist data\logs\scrape_recipes.log move /y data\logs\scrape_recipes.log data\logs\scrape_recipes_prev.log >nul

powershell -NoProfile -WindowStyle Hidden -Command ^
  "Start-Process -FilePath '%~dp0..\.venv\Scripts\python.exe'" ^
  " -ArgumentList '-u','-m','scrapers.article_scraper','--domains','https://lifehacker.ru','--include','/(kak|chto|pochemu|skolko|zachem|kakoj|kakie|nuzhno|mozhno|luchshe|sovety|lajfhaki|recept|zdorove)','--exclude','/(tag|tags|author|page|search|login|cart|news|special)/','--max-urls','20000','--out','data\raw','--source-name','howto','--concurrency','6','--interval','0.35'" ^
  " -WorkingDirectory '%~dp0.'" ^
  " -WindowStyle Hidden" ^
  " -RedirectStandardOutput '%~dp0data\logs\scrape_howto.log'" ^
  " -RedirectStandardError '%~dp0data\logs\scrape_howto.err'"

powershell -NoProfile -WindowStyle Hidden -Command ^
  "Start-Process -FilePath '%~dp0..\.venv\Scripts\python.exe'" ^
  " -ArgumentList '-u','-m','scrapers.article_scraper','--domains','https://eda.ru','--include','/recepty/.+-[0-9]+$','--exclude','/(tag|author|page|search|podborki|afishaeda)/','--max-urls','8000','--out','data\raw','--source-name','recipes','--include-tables','--concurrency','6','--interval','0.35'" ^
  " -WorkingDirectory '%~dp0.'" ^
  " -WindowStyle Hidden" ^
  " -RedirectStandardOutput '%~dp0data\logs\scrape_recipes.log'" ^
  " -RedirectStandardError '%~dp0data\logs\scrape_recipes.err'"

echo Two scrapes started in the background (no windows).
echo   howto:   data\raw\howto.jsonl    log data\logs\scrape_howto.log
echo   recipes: data\raw\recipes.jsonl  log data\logs\scrape_recipes.log
echo   stop:    stop_scrape_data.cmd
ping -n 6 127.0.0.1 >nul

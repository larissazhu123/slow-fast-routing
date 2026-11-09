@echo off
cd /d "%~dp0"
set LOG=%~dp0run_log_wsl.txt
echo Started %date% %time% > "%LOG%"
echo Running in WSL. Progress is written to run_log_wsl.txt. Leave this window open.
wsl -l -v >> "%LOG%" 2>&1
wsl --cd "%~dp0." -e bash ./run_wsl.sh >> "%LOG%" 2>&1
if errorlevel 1 (
  echo FAILED>> "%LOG%"
  echo Something failed. See run_log_wsl.txt.
) else (
  echo All done. You can close this window.
)
pause

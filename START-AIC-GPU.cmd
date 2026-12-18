@echo off
setlocal
cd /d "%~dp0"
set "AIC_JETBOT=%USERPROFILE%\miniconda3\envs\jetbot"
if not exist "%AIC_JETBOT%\python.exe" (
    echo Khong tim thay moi truong jetbot.
    pause
    exit /b 1
)
set "PATH=%AIC_JETBOT%;%AIC_JETBOT%\Library\bin;%AIC_JETBOT%\Scripts;%PATH%"
"%AIC_JETBOT%\python.exe" -X utf8 -B app.py --device cuda --open
if errorlevel 1 pause

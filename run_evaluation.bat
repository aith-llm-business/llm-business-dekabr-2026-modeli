@echo off
setlocal
chcp 65001 >nul
pushd "%~dp0" || exit /b 1

set "CHECK_PYTHON=%LOCALAPPDATA%\Python\bin\python.exe"
if exist "%CHECK_PYTHON%" goto local_python
set "CHECK_PYTHON=%USERPROFILE%\AppData\Local\Python\bin\python.exe"
if exist "%CHECK_PYTHON%" goto local_python
python --version >nul 2>&1
if not errorlevel 1 goto path_python
py -3 --version >nul 2>&1
if not errorlevel 1 goto launcher_python

echo Python 3 not found. Install Python 3.10 or newer from python.org.
set "CHECK_EXIT=1"
goto finish

:local_python
"%CHECK_PYTHON%" -X utf8 evaluate.py --summary
set "CHECK_EXIT=%ERRORLEVEL%"
goto finish

:path_python
python -X utf8 evaluate.py --summary
set "CHECK_EXIT=%ERRORLEVEL%"
goto finish

:launcher_python
py -3 -X utf8 evaluate.py --summary
set "CHECK_EXIT=%ERRORLEVEL%"

:finish
echo.
if not "%CHECK_EXIT%"=="0" echo Evaluation could not be completed. Exit code: %CHECK_EXIT%
pause
popd
exit /b %CHECK_EXIT%

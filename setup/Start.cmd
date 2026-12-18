@echo off
setlocal DisableDelayedExpansion
pushd "%~dp0" || exit /b 1
call Setup.cmd --launch %*
set "RESULT=%ERRORLEVEL%"
popd
if not "%RESULT%"=="0" if "%~1"=="" pause
exit /b %RESULT%

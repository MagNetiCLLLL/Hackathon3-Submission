@echo off
setlocal DisableDelayedExpansion
pushd "%~dp0setup" || exit /b 1
call .\Start.cmd %*
set "RESULT=%ERRORLEVEL%"
popd
exit /b %RESULT%

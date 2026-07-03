@echo off
setlocal

pushd "%~dp0" >nul

echo Cleaning build outputs...

if exist "build" (
    rmdir /s /q "build"
    echo Removed build
)

if exist "dist" (
    rmdir /s /q "dist"
    echo Removed dist
)

if exist "release" (
    rmdir /s /q "release"
    echo Removed release
)

for %%F in (*.spec) do (
    del /f /q "%%F"
    echo Removed %%F
)

for /d /r %%D in (__pycache__) do (
    if exist "%%D" (
        rmdir /s /q "%%D"
        echo Removed %%D
    )
)

del /s /q "*.pyc" "*.pyo" >nul 2>nul

echo Clean complete.

popd >nul
endlocal

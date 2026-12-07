@echo off
echo ============================================================
echo  Starting BharatShodh - National Research Paper Search Engine
echo  URL: http://127.0.0.1:8000
echo ============================================================
cd /d "%~dp0"
start "" http://127.0.0.1:8000
C:\Users\Shristi\anaconda3\python.exe -m backend.app
pause

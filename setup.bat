@echo off
echo ============================================================
echo  BharatShodh - National Research Paper Search Engine Setup
echo ============================================================
echo.
echo [1/3] Installing Python dependencies (if needed)...
C:\Users\Shristi\anaconda3\python.exe -m pip install -r requirements.txt
echo.
echo [2/3] Pre-computing 384-dim Transformer embeddings...
C:\Users\Shristi\anaconda3\python.exe scripts\build_embeddings.py
echo.
echo [3/3] Running automated test suite...
C:\Users\Shristi\anaconda3\python.exe -m pytest -v
echo.
echo Setup complete! Run start.bat to launch the search engine.
pause

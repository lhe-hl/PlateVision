@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe py -3.12 -m venv .venv || goto fail
.venv\Scripts\python.exe -c "import fastapi,cv2,onnxruntime,uvicorn,multipart,PIL" 2>nul || .venv\Scripts\python.exe -m pip install -r requirements.txt || goto fail
.venv\Scripts\python.exe setup_models.py || goto fail
if not exist dist\index.html (
 call npm ci || goto fail
 call npm run build || goto fail
)
.venv\Scripts\python.exe run.py --open
if errorlevel 1 goto fail
exit /b
:fail
pause
exit /b 1

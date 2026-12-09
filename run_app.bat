@echo off
title He Thong Nhan Dien Am Nhac - Streamlit App
cd /d "%~dp0"

echo Dang khoi dong Web Demo...
set "PATH=%~dp0env\Scripts;%PATH%"
env\Scripts\python.exe -m streamlit run app_v2.
@echo off
title He Thong Nhan Dien Am Nhac - Streamlit App
cd /d "%~dp0"

:: 1. Kich hoat moi truong ao env
call env\Scripts\activate

:: 2. Khoi chay Streamlit App
echo Dang khoi dong Web Demo...
streamlit run app_v2.py

pause
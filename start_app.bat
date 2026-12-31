@echo off
cd /d %~dp0
if not exist .venv python -m venv .venv
call .venv\Scripts\activate
python -c "import streamlit, torch, sklearn, plotly, pandas, matplotlib, scipy, PIL; assert streamlit.__version__ >= '1.51'" 2>nul || pip install -r requirements.txt
streamlit run app.py
pause

#!/bin/bash
set -e
cd "$(dirname "$0")"
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -c "from src.training import train_models; b=train_models(force=True); print('Selected:', b['best_model_name']); print('Test metrics:', b['test_scores'])"
streamlit run app.py

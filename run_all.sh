#!/bin/bash
set -e
cd "$(dirname "$0")"
pip install -q -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace pairs_trading.ipynb
python3 build_report.py

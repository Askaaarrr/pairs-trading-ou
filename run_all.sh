#!/bin/bash
set -e
cd "$(dirname "$0")"
pip install -q -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace part1_cointegration_ou.ipynb part2_finite_horizon.ipynb
python3 build_report.py
python3 build_report_part2.py

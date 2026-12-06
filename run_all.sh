#!/bin/bash
# Downloads data, runs the notebook end to end, builds the PDF write-up.
set -e
cd "$(dirname "$0")"
python3 -m pip install -q -r requirements.txt
python3 -m jupyter nbconvert --to notebook --execute --inplace pairs_trading.ipynb
python3 build_report.py
echo "Done. See results/ and pairs_trading.ipynb"

#!/bin/bash
# Double-click to start PTB Risk Assist (keep this file inside the ptb_desktop folder)
cd "$(dirname "$0")"
if [ -f venv/bin/activate ]; then source venv/bin/activate
elif [ -f .venv/bin/activate ]; then source .venv/bin/activate
else eval "$(conda shell.bash hook)" && conda activate ptb; fi
python main.py

#!/bin/bash
# Starts the operator station. Run from anywhere; uses ./venv if it exists.
cd "$(dirname "$0")/gui" || exit 1
[ -f ../venv/bin/activate ] && source ../venv/bin/activate

unset QT_QPA_PLATFORM_PLUGIN_PATH
unset QT_PLUGIN_PATH

python main.py

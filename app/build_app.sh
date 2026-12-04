#!/usr/bin/env bash
# Build "PTB Risk Assist.app" (macOS) or the app folder (Windows/Linux) with PyInstaller.
# Run from this folder, inside the environment where requirements-build.txt is installed:   bash build_app.sh
set -e
cd "$(dirname "$0")"
python -c "import PyInstaller" 2>/dev/null || pip install -r requirements-build.txt
python main.py --selftest
rm -rf build dist
SEP=":"; [[ "$OSTYPE" == msys* || "$OSTYPE" == cygwin* || "$OSTYPE" == win32 ]] && SEP=";"
pyinstaller --noconfirm --clean --windowed \
  --name "PTB Risk Assist" \
  --icon assets/icon.png \
  --add-data "model${SEP}model" \
  --add-data "assets${SEP}assets" \
  --hidden-import sklearn.ensemble._forest \
  --hidden-import sklearn.tree._classes \
  --exclude-module shap --exclude-module numba --exclude-module tkinter --exclude-module PyQt5 --exclude-module PyQt6 \
  --exclude-module pkg_resources --exclude-module pyarrow --exclude-module cryptography --exclude-module IPython \
  --exclude-module pytest --exclude-module notebook \
  main.py
echo
echo "Done. App is in:  dist/"
ls dist

#!/usr/bin/env bash
# Legt eine virtuelle Umgebung an und installiert alle benötigten Pakete.
#
#   ./setup.sh            # venv in .venv, Standard-PyTorch
#   ./setup.sh --cpu      # PyTorch nur für CPU (deutlich kleinerer Download)
#   VENV_DIR=env ./setup.sh
#   PYTHON=python3.12 ./setup.sh
set -euo pipefail

cd "$(dirname "$0")"

VENV_DIR="${VENV_DIR:-.venv}"
PYTHON="${PYTHON:-python3}"
CPU_ONLY=0

for arg in "$@"; do
    case "$arg" in
        --cpu) CPU_ONLY=1 ;;
        -h|--help) sed -n '2,8p' "$0"; exit 0 ;;
        *) echo "Unbekannte Option: $arg" >&2; exit 1 ;;
    esac
done

if ! command -v "$PYTHON" >/dev/null 2>&1; then
    echo "Python-Interpreter '$PYTHON' nicht gefunden." >&2
    exit 1
fi

if [ ! -d "$VENV_DIR" ]; then
    echo ">> Erzeuge virtuelle Umgebung in $VENV_DIR mit $("$PYTHON" --version)"
    "$PYTHON" -m venv "$VENV_DIR"
else
    echo ">> Verwende bestehende virtuelle Umgebung $VENV_DIR"
fi

PIP="$VENV_DIR/bin/python -m pip"
$PIP install --upgrade pip

if [ "$CPU_ONLY" = 1 ]; then
    echo ">> Installiere PyTorch (CPU)"
    $PIP install torch --index-url https://download.pytorch.org/whl/cpu
fi

echo ">> Installiere Pakete aus requirements.txt"
$PIP install -r requirements.txt

echo ">> Prüfe Installation"
"$VENV_DIR/bin/python" -c "import OCP, torch, numpy, matplotlib; print('OCP', getattr(OCP, '__version__', '?'), '| torch', torch.__version__, '| numpy', numpy.__version__)"

echo
echo "Fertig. Aktivieren mit:  source $VENV_DIR/bin/activate"

#!/bin/bash

# Configuration
VENV_NAME=".venv-llm-evals"
PYTHON_BIN="$VENV_NAME/bin/python"

setup() {
    echo "Setting up virtual environment..."
    python3 -m venv "$VENV_NAME"
    "$VENV_NAME/bin/pip" install -r requirements.txt
    echo "Setup complete."
}

run() {
    if [ ! -d "$VENV_NAME" ]; then
        echo "Virtual environment not found. Please run: ./manage.sh setup"
        exit 1
    fi
    export PYTHONPATH=$PYTHONPATH:.
    "$PYTHON_BIN" src/main.py "$@"
}

results() {
    echo "Recent results (last 10):"
    ls -lt results/ | head -n 11
}

test() {
    if [ ! -d "$VENV_NAME" ]; then
        echo "Virtual environment not found. Please run: ./manage.sh setup"
        exit 1
    fi
    export PYTHONPATH=$PYTHONPATH:.
    "$VENV_NAME/bin/pytest" tests/
}

case "$1" in
    setup)
        setup
        ;;
    run)
        shift
        run "$@"
        ;;
    results)
        results
        ;;
    test)
        test
        ;;
    *)
        echo "Usage: $0 {setup|run [args]|results|test}"
        exit 1
esac

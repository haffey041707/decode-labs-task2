#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
/usr/local/bin/python3 -u "$(pwd)/main.py"

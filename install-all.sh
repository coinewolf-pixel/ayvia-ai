#!/usr/bin/env bash
# Обёртка: полная установка = bootstrap-new-machine.sh
set -euo pipefail
cd "$(dirname "$0")"
exec bash bootstrap-new-machine.sh "$@"

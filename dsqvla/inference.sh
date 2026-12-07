#!/usr/bin/env bash
# python -m needs the repository root as the working directory, wherever this is called from.
set -e
cd "$(dirname "$(readlink -f "$0")")/.."
source .venv/bin/activate
exec python -m dsqvla.inference "$@"

#!/usr/bin/env bash
# Update the iMac to the latest code and check it still works.
# Run on the iMac:  cd ~/mercari-lister && ./scripts/update_imac.sh
set -euo pipefail

cd "$(dirname "$0")/.."

if [ "$(uname -s)" != "Darwin" ]; then
  echo "update_imac.sh is for the iMac (macOS). Skipped on $(uname -s)."
  exit 0
fi

git pull
uv sync
uv run lister doctor

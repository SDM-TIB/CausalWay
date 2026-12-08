#!/bin/bash
# Build every dataset in kgs/config.ini with SDM-RDFizer (paths are relative to the repository root).
set -euo pipefail
cd "$(dirname "$0")/.."
python -m rdfizer -c kgs/config.ini

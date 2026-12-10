#!/usr/bin/env bash
# Runs the data steps of distillation one after another, unattended:
# write inputs -> label -> build (+ "already known" extras) -> label extras -> build.
# Every step resumes where it left off, so this can simply be rerun.
#
#   OLLAMA_URL=http://127.0.0.1:11435/api/generate bash distill/run-data.sh
set -euo pipefail
cd "$(dirname "$0")/.."
LOG=distill/data/pipeline.log
step() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOG"; }

step "1/5 writing inputs"
npx tsx distill/generate.ts >> distill/data/generate.log 2>&1
step "2/5 labelling"
npx tsx distill/label.ts >> distill/data/label.log 2>&1
step "3/5 building + adding 'already known' memory cases"
npx tsx distill/build.ts --augment >> "$LOG" 2>&1
step "4/5 labelling the extra cases"
npx tsx distill/label.ts >> distill/data/label.log 2>&1
step "5/5 final build"
npx tsx distill/build.ts >> "$LOG" 2>&1
step "done"

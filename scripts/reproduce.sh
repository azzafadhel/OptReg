#!/usr/bin/env bash
# Regenerate the CSV files in results/. About 30 minutes on one CPU core.
# The MOF tasks need data/mof.csv (see data/README.md) and are skipped without it.
set -euo pipefail
cd "$(dirname "$0")/.."

main_tasks=(cof)
lambda_tasks=(cof)
if [[ -f data/mof.csv ]]; then
    main_tasks+=(mof_ug mof_uv)
    lambda_tasks+=(mof_uv)
else
    echo "data/mof.csv not found: skipping the MOF tasks"
fi

# Table 1, and the appendix tables over n and b
python -m optreg --task "${main_tasks[@]}" --method optreg mse --n 3000 4000 \
    --b 100 150 200 250 300 --out results/main.csv

# Table 3: weight on the MSE term
python -m optreg --task "${lambda_tasks[@]}" --lam 0.1 1 10 --out results/lambda.csv

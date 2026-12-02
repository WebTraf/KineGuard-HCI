#!/usr/bin/env bash
# Builds deploy/kineguard/ : the folder that gets deployed to Vercel (final website).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/deploy/kineguard"

# keep Vercel's project link (.vercel/) between builds
if [ -d "$OUT/.vercel" ]; then mv "$OUT/.vercel" "$ROOT/deploy/.vercel_link"; fi
rm -rf "$OUT"
mkdir -p "$OUT/api" "$OUT/models" "$OUT/data" "$OUT/src" "$OUT/class_demo" "$OUT/results" "$OUT/figures" "$OUT/paper"
if [ -d "$ROOT/deploy/.vercel_link" ]; then mv "$ROOT/deploy/.vercel_link" "$OUT/.vercel"; fi

cp "$ROOT/deploy/vercel/index.py" "$OUT/api/"
cp "$ROOT/deploy/vercel/requirements.txt" "$ROOT/deploy/vercel/.python-version" "$OUT/"
cp -r "$ROOT/website" "$OUT/"
rm -rf "$OUT/website/__pycache__" "$OUT/website/users.db" "$OUT/website/Dockerfile" "$OUT/website/Procfile"
cp "$ROOT/src/feature_engineering.py" "$OUT/src/"
cp -r "$ROOT/sample_sessions" "$OUT/"
cp "$ROOT/data/demo_surgical_mri_session.csv" "$ROOT/data/demo_midas_touch_challenge.csv" "$OUT/data/"
cp "$ROOT/class_demo/kineguard_class_demo.csv" "$OUT/class_demo/"
cp "$ROOT/results/benchmark_metrics.json" "$OUT/results/"
cp "$ROOT"/figures/*.png "$OUT/figures/"
cp "$ROOT/paper/Term_Paper_Final_24MCCE02_Nitai_Dasa_Agrawal.pdf" "$OUT/paper/"
cp "$ROOT/models/kinefusion_bundle.joblib" "$OUT/models/"
echo "Built $OUT ($(du -sh --exclude=.vercel "$OUT" | cut -f1))"

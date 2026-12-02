#!/usr/bin/env bash
# Rebuilds the site and publishes it to Vercel (production).
# First time only: run  npx --yes vercel@50.44.0 login
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
"$ROOT/deploy/build_vercel.sh"
cd "$ROOT/deploy/kineguard"
npx --yes vercel@50.44.0 deploy --prod --yes

#!/usr/bin/env bash
# Reproduce the B1 A2-adapter pipeline. Requires:
#   - Minecraft 1.21.6 server on 25568/25577
#   - nvn bridge on 8930 (tools/nvn-bridge.mjs)
#   - v2 base checkpoint (BASE) from the v1->v2 path
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT/rl"
BASE="${BASE:-runs/nvn-general-pointer/obs-v2/1v2-ft/policy.pt}"
DATASET="${DATASET:-runs/nvn-general-pointer/obs-v2/dual-bc/dataset.npz}"
OUT="${OUT:-runs/nvn-general-pointer/obs-v2/dual-bc/adapter}"
PORT="${PORT:-8930}"

if [[ ! -f "$DATASET" ]]; then
  .venv/bin/python -B -m mc_rl.collect_dual_bc --port "$PORT" --episodes 100 --out "$DATASET"
fi

.venv/bin/python -B -m mc_rl.train_dual_bc \
  --dataset "$DATASET" --init "$BASE" --out "$OUT" \
  --epochs 3 --lr 1e-4 --a2-adapter-only

.venv/bin/python -B -m mc_rl.eval_dual_2v2 \
  --checkpoint "$OUT/policy.pt" --port "$PORT" --episodes 50 --seed 995000 \
  --out "$OUT/eval-2v2-50.json"

.venv/bin/python -B -m mc_rl.eval_entity_pointer --nvn --obs-v2 \
  --a-size 1 --b-size 2 --b-hp 12 --max-entities 7 --recurrent \
  --b-behavior standard --b-gear default --distance 3.5 \
  --checkpoint "$OUT/policy.pt" --port "$PORT" --episodes 25 --seed 1001000 \
  --out "$OUT/eval-1v2-25b.json"

.venv/bin/python -B -m mc_rl.eval_entity_pointer --nvn --obs-v2 \
  --a-size 3 --b-size 3 --b-hp 12 --max-entities 7 --recurrent \
  --b-behavior standard --b-gear default --distance 3.5 \
  --checkpoint "$OUT/policy.pt" --port "$PORT" --episodes 30 --seed 1002000 \
  --out "$OUT/eval-3v3-30.json"

.venv/bin/python -B -m mc_rl.eval_entity_pointer --nvn --obs-v2 \
  --a-size 4 --b-size 4 --b-hp 12 --max-entities 7 --recurrent \
  --b-behavior standard --b-gear default --distance 3.5 \
  --checkpoint "$OUT/policy.pt" --port "$PORT" --episodes 30 --seed 1003000 \
  --out "$OUT/eval-4v4-30.json"

echo "done: $OUT"

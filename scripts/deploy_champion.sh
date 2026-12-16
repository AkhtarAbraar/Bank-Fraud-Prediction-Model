#!/usr/bin/env bash
# Deploy model champion dari MLflow Registry ke fraud-api (Appendix E, L1).
#
# Menggantikan Task 9 Step 2-5 dengan satu perintah. Berhenti TANPA menyentuh
# API kalau pull/sha gagal atau parity gate gagal.
#
# Usage (di VPS):
#   sudo /opt/fraud-api/scripts/deploy_champion.sh
#
# Exit: 0 = deployed; !=0 = API tetap di versi lama.
set -euo pipefail

REPO=${REPO:-/opt/fraud-api}
MLFLOW_VENV=${MLFLOW_VENV:-/opt/mlflow/.venv/bin/python}
API_VENV=${API_VENV:-$REPO/.venv/bin/python}
MODELS=$REPO/api/models
STAGE=${STAGE:-/tmp/champion-deploy}
PW_FILE=${PW_FILE:-/opt/mlflow/mlflow.env}
TRACKING_URI=${MLFLOW_TRACKING_URI:-http://127.0.0.1:5000}

die() { echo "FAILED: $*" >&2; exit 1; }

[[ $EUID -eq 0 ]] || die "jalankan dengan sudo"
[[ -f $PW_FILE ]] || die "$PW_FILE tidak ada"
[[ -d $REPO ]] || die "repo tidak ditemukan: $REPO"

cd "$REPO"
rm -rf "$STAGE"

PW=$(sed -n 's/^MLFLOW_AUTH_ADMIN_PASSWORD=//p' "$PW_FILE")
[[ -n $PW ]] || die "MLFLOW_AUTH_ADMIN_PASSWORD kosong di $PW_FILE"

echo "==> 1/4 pull champion"
MLFLOW_TRACKING_URI="$TRACKING_URI" \
MLFLOW_TRACKING_USERNAME=admin \
MLFLOW_TRACKING_PASSWORD="$PW" \
PYTHONIOENCODING=utf-8 \
MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT=true \
MLFLOW_DISABLE_AGENT_HINT=1 \
  "$MLFLOW_VENV" api/pull_champion.py --out "$STAGE" \
  || die "pull atau sha mismatch — API tidak disentuh"

echo "==> 2/4 backup + install pkl"
cp -f "$MODELS/model.pkl"    "$MODELS/model.pkl.bak"
cp -f "$MODELS/model.joblib" "$MODELS/model.joblib.bak"
install -m 644 "$STAGE/champion_pkl/model.pkl" "$MODELS/model.pkl"

echo "==> 3/4 export + parity gate"
if ! "$API_VENV" api/export_model.py; then
  cp -f "$MODELS/model.pkl.bak" "$MODELS/model.pkl"
  die "parity gagal — model lama dipulihkan, API tidak disentuh"
fi
NEW_VERSION=$("$API_VENV" - <<'PY'
import hashlib
print(hashlib.sha256(open("api/models/model.joblib","rb").read()).hexdigest()[:12])
PY
)

echo "==> 4/4 restart + smoke test"
chown -R www-data:www-data "$MODELS"
systemctl restart fraud-api
for _ in $(seq 1 20); do
  curl -sf --max-time 2 http://127.0.0.1:8000/health >/dev/null 2>&1 && break
  sleep 1
done
curl -sf --max-time 5 http://127.0.0.1:8000/health | grep -q "\"model_version\":\"$NEW_VERSION\"" \
  || die "health tidak melaporkan $NEW_VERSION — cek: journalctl -u fraud-api -n 50"

echo "OK: deployed model_version=$NEW_VERSION"
#!/usr/bin/env bash
# Smoke-test a deployed scoring API: ./scripts/smoke_test.sh https://<your-service>.onrender.com
set -euo pipefail
URL="${1:-http://localhost:8000}"
KEY_HEADER=()
[[ -n "${API_KEY:-}" ]] && KEY_HEADER=(-H "X-API-Key: ${API_KEY}")

echo "== waiting for ${URL}/ready (free tiers can cold-start ~60s)"
for _ in $(seq 1 45); do curl -fsS "${URL}/ready" >/dev/null 2>&1 && break; sleep 2; done
curl -fsS "${URL}/ready"; echo

echo "== /v1/model-info"
curl -fsS "${URL}/v1/model-info" | head -c 400; echo; echo

echo "== /v1/explain (risky applicant: 2-month payment delays)"
curl -fsS -X POST "${URL}/v1/explain" ${KEY_HEADER[@]+"${KEY_HEADER[@]}"} -H "Content-Type: application/json" -d '{
  "applicant": {
    "credit_limit": 50000, "sex": 1, "education": 2, "marital_status": 2, "age": 28,
    "repay_status_sep": 2, "repay_status_aug": 2, "repay_status_jul": 0,
    "repay_status_jun": 0, "repay_status_may": 0, "repay_status_apr": 0,
    "bill_amount_sep": 48000, "bill_amount_aug": 47000, "bill_amount_jul": 46000,
    "bill_amount_jun": 30000, "bill_amount_may": 20000, "bill_amount_apr": 10000,
    "paid_amount_sep": 0, "paid_amount_aug": 1000, "paid_amount_jul": 1500,
    "paid_amount_jun": 1000, "paid_amount_may": 1000, "paid_amount_apr": 1000
  },
  "top_n": 3
}'; echo
echo "== OK"

#!/usr/bin/env bash
set -euo pipefail
umask 077

export PATH="/usr/local/bin:/usr/bin:/bin"
CONTROL_PLANE_DIR="/opt/samav/control-plane"
cd "${CONTROL_PLANE_DIR}"

if [ ! -f "${CONTROL_PLANE_DIR}/.env" ]; then
  echo "Missing ${CONTROL_PLANE_DIR}/.env" >&2
  exit 1
fi

set -a
# shellcheck disable=SC1091
source "${CONTROL_PLANE_DIR}/.env"
set +a

TMP_FILE="$(mktemp /tmp/samav-mlflow-pg-XXXXXX.dump)"
cleanup() {
  rm -f "${TMP_FILE}"
}
trap cleanup EXIT

TS="$(date -u +%Y%m%dT%H%M%SZ)"
docker compose exec -T postgres pg_dump -U "${POSTGRES_USER}" -d "${POSTGRES_DB}" --format=custom --compress=9 > "${TMP_FILE}"

if [ ! -s "${TMP_FILE}" ]; then
  echo "pg_dump produced an empty backup archive" >&2
  exit 1
fi

aws s3 cp "${TMP_FILE}" "s3://${MLOPS_S3_BUCKET}/pg-backups/mlflow_${TS}.dump" \
  --sse aws:kms \
  --sse-kms-key-id "${KMS_KEY_ARN}" \
  --region "${AWS_REGION}"

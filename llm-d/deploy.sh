#!/usr/bin/env bash
# deploy.sh — Helm install / upgrade of llm-d on the AICR Kubernetes cluster
#
# Prerequisites:
#   - kubectl configured for the AICR kube context
#   - helm v3+
#   - access to the llm-d chart repo (add if missing)
#
# Usage:
#   export LLM_D_NAMESPACE=llm-d
#   export LLM_D_RELEASE_NAME=llm-d-aicr
#   bash deploy.sh
#
# Dry-run:
#   DRY_RUN=1 bash deploy.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
VALUES_FILE="${SCRIPT_DIR}/values-override.yaml"

# Optional cluster secrets / defaults from .env
if [[ -f "${REPO_ROOT}/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "${REPO_ROOT}/.env"
  set +a
fi

NAMESPACE="${LLM_D_NAMESPACE:-llm-d}"
RELEASE_NAME="${LLM_D_RELEASE_NAME:-llm-d-aicr}"
CHART="${LLM_D_CHART:-llm-d/llm-d}"
DRY_RUN="${DRY_RUN:-0}"

echo "==> llm-d deploy (AICR)"
echo "    namespace: ${NAMESPACE}"
echo "    release:   ${RELEASE_NAME}"
echo "    chart:     ${CHART}"
echo "    values:    ${VALUES_FILE}"

# Ensure the llm-d Helm repo is registered (idempotent).
# Chart location may change; override LLM_D_CHART / add repo URL as needed.
if ! helm repo list 2>/dev/null | grep -qE '^llm-d[[:space:]]'; then
  echo "==> Adding llm-d Helm repository (if URL is configured) ..."
  # Students: set LLM_D_HELM_REPO_URL in .env when the official chart URL is confirmed.
  if [[ -n "${LLM_D_HELM_REPO_URL:-}" ]]; then
    helm repo add llm-d "${LLM_D_HELM_REPO_URL}"
    helm repo update
  else
    echo "WARN: LLM_D_HELM_REPO_URL not set; assuming chart '${CHART}' is already available."
  fi
fi

kubectl get namespace "${NAMESPACE}" >/dev/null 2>&1 \
  || kubectl create namespace "${NAMESPACE}"

HELM_ARGS=(
  upgrade --install "${RELEASE_NAME}" "${CHART}"
  --namespace "${NAMESPACE}"
  --create-namespace
  --values "${VALUES_FILE}"
  --wait
  --timeout 15m
)

if [[ "${DRY_RUN}" == "1" ]]; then
  HELM_ARGS+=(--dry-run)
  echo "==> Dry-run mode"
fi

echo "==> helm ${HELM_ARGS[*]}"
helm "${HELM_ARGS[@]}"

echo "==> Deploy finished. Check pods:"
echo "    kubectl -n ${NAMESPACE} get pods -o wide"

#!/usr/bin/env sh
# Populate azd env with the deployer's object ID, UPN, and public IP so the
# Bicep can wire up the Postgres Entra admin + firewall rule.
set -eu

for command_name in az azd curl; do
  if ! command -v "$command_name" >/dev/null 2>&1; then
    echo "$command_name is required" >&2
    exit 1
  fi
done

az account show >/dev/null

if [ -z "${AZURE_PRINCIPAL_ID:-}" ]; then
  AZURE_PRINCIPAL_ID=$(az ad signed-in-user show --query id -o tsv)
  azd env set AZURE_PRINCIPAL_ID "$AZURE_PRINCIPAL_ID"
fi

if [ -z "${AZURE_PRINCIPAL_NAME:-}" ]; then
  AZURE_PRINCIPAL_NAME=$(az ad signed-in-user show --query userPrincipalName -o tsv)
  azd env set AZURE_PRINCIPAL_NAME "$AZURE_PRINCIPAL_NAME"
fi

# All data-plane endpoints are public but restricted to exactly this IPv4
# address. Set DEPLOYER_IP_ADDRESS explicitly when deploying behind a proxy,
# VPN, or corporate egress gateway.
if [ -z "${DEPLOYER_IP_ADDRESS:-}" ]; then
  IP=$(curl -fsS https://api.ipify.org || true)
  if ! printf '%s\n' "$IP" | awk -F. '
    NF != 4 { exit 1 }
    {
      for (i = 1; i <= 4; i++) {
        if ($i !~ /^[0-9]+$/ || $i < 0 || $i > 255) exit 1
      }
    }
  '; then
    echo "Could not detect a valid public IPv4 address. Set DEPLOYER_IP_ADDRESS with 'azd env set' and retry." >&2
    exit 1
  fi
  DEPLOYER_IP_ADDRESS=$IP
  azd env set DEPLOYER_IP_ADDRESS "$DEPLOYER_IP_ADDRESS"
fi

echo "preprovision: principal=$AZURE_PRINCIPAL_NAME ($AZURE_PRINCIPAL_ID), allowed IP=$DEPLOYER_IP_ADDRESS"

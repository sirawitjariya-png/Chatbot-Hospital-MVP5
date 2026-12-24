#!/usr/bin/env bash
# Run ONCE, after the first ./deploy.sh has created the service,
# in Cloud Shell or any terminal logged in to gcloud as a project owner.
# Lets GitHub Actions in this one repo (main branch only) deploy to Cloud Run.
set -euo pipefail

PROJECT="phupha-chatbot"
REGION="asia-southeast1"
AR_REPO="chatbot-repo"
SERVICE="hospital-chatbot-v5"
GITHUB_REPO="sirawitjariya-png/Chatbot-Hospital-MVP5"

SA="github-deployer@$PROJECT.iam.gserviceaccount.com"
PROJECT_NUMBER=$(gcloud projects describe "$PROJECT" --format "value(projectNumber)")
POOL="projects/$PROJECT_NUMBER/locations/global/workloadIdentityPools/github"

gcloud services enable iamcredentials.googleapis.com sts.googleapis.com --project "$PROJECT"

# 1. The account GitHub will act as
gcloud iam service-accounts create github-deployer --project "$PROJECT"
sleep 10   # new accounts take a moment to become usable

# 2. Permissions: push images, deploy this service, use its runtime account
gcloud artifacts repositories add-iam-policy-binding "$AR_REPO" \
  --location "$REGION" --project "$PROJECT" \
  --member "serviceAccount:$SA" --role roles/artifactregistry.writer

gcloud run services add-iam-policy-binding "$SERVICE" \
  --region "$REGION" --project "$PROJECT" \
  --member "serviceAccount:$SA" --role roles/run.developer

RUNTIME_SA=$(gcloud run services describe "$SERVICE" \
  --region "$REGION" --project "$PROJECT" \
  --format "value(spec.template.spec.serviceAccountName)")
RUNTIME_SA="${RUNTIME_SA:-$PROJECT_NUMBER-compute@developer.gserviceaccount.com}"
gcloud iam service-accounts add-iam-policy-binding "$RUNTIME_SA" \
  --project "$PROJECT" \
  --member "serviceAccount:$SA" --role roles/iam.serviceAccountUser

# 3. Trust GitHub, but only this repo's main branch
gcloud iam workload-identity-pools create github \
  --location global --project "$PROJECT"

gcloud iam workload-identity-pools providers create-oidc github-provider \
  --location global --project "$PROJECT" \
  --workload-identity-pool github \
  --issuer-uri "https://token.actions.githubusercontent.com" \
  --attribute-mapping "google.subject=assertion.sub,attribute.repository=assertion.repository" \
  --attribute-condition "assertion.repository == '$GITHUB_REPO' && assertion.ref == 'refs/heads/main'"

gcloud iam service-accounts add-iam-policy-binding "$SA" \
  --project "$PROJECT" \
  --role roles/iam.workloadIdentityUser \
  --member "principalSet://iam.googleapis.com/$POOL/attribute.repository/$GITHUB_REPO"

echo
echo "Add these in GitHub > Settings > Secrets and variables > Actions > Variables:"
echo "GCP_WIF_PROVIDER=$POOL/providers/github-provider"
echo "GCP_SERVICE_ACCOUNT=$SA"

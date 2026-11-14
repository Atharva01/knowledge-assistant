#!/usr/bin/env bash
# Build the image, push it to ECR, and tell the server to pull it and restart.
# Needs: docker, the AWS CLI (logged in: `aws configure`), and `terraform apply` already done.
set -euo pipefail
cd "$(dirname "$0")/.."

out() { terraform -chdir=terraform output -raw "$1"; }
REGION=$(out region); REPO=$(out ecr_repository_url); INSTANCE=$(out instance_id)

aws ecr get-login-password --region "$REGION" | docker login --username AWS --password-stdin "${REPO%%/*}"
docker build --platform linux/amd64 -t "$REPO:latest" .
docker push "$REPO:latest"

# Run /opt/app/update.sh on the server through SSM (no SSH). The first run downloads several GB, so poll for a while.
CMD=$(aws ssm send-command --region "$REGION" --instance-ids "$INSTANCE" --document-name AWS-RunShellScript \
  --parameters 'commands=["/opt/app/update.sh"]' --query Command.CommandId --output text)
while :; do
  STATUS=$(aws ssm get-command-invocation --region "$REGION" --command-id "$CMD" --instance-id "$INSTANCE" --query Status --output text 2>/dev/null || echo Pending)
  case "$STATUS" in Pending|InProgress|Delayed) sleep 10 ;; *) break ;; esac
done
aws ssm get-command-invocation --region "$REGION" --command-id "$CMD" --instance-id "$INSTANCE" \
  --query '[Status, StandardOutputContent, StandardErrorContent]' --output text | tail -30
echo "Status: $STATUS"
echo "App: $(out url)   (the first start downloads the reranker and Docling models: allow a few minutes)"
[ "$STATUS" = Success ]

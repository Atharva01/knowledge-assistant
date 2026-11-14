# Deploying to AWS

One EC2 instance runs three containers (app, Ollama for embeddings, Caddy for HTTPS) from `docker-compose.yml`.
Terraform builds everything around it. All data lives on a separate encrypted disk, snapshotted nightly.

## Try it locally first

```
echo "JWT_SECRET=$(python -c 'import secrets; print(secrets.token_urlsafe(48))')" > .env
echo "DEEPSEEK_API_KEY=sk-..." >> .env
docker compose up --build        # then open http://localhost
```
Data goes to `./data/`. The first start downloads the embedding model, the reranker and (on the first upload) Docling's models.

## Deploy

Needs the AWS CLI and credentials (`aws configure`) for an account you are happy to be billed on.

```
cd terraform
cp terraform.tfvars.example terraform.tfvars      # set budget_email at least
terraform init
terraform plan                                     # read it: this is what will be created
terraform apply                                    # costs money from here on
```
Then, once:
```
# the command is printed by `terraform output deepseek_key_command`
aws ssm put-parameter --name /rag-one-shot/deepseek-api-key --type SecureString --overwrite --value sk-...
deploy/deploy.sh                                   # build, push to ECR, restart the stack on the server
```
Open `terraform output url`. Create the first account with a shell on the server
(`terraform output shell_command`, then `docker compose -f /opt/app/docker-compose.yml exec app python -m backend.create_user <name>`),
because sign-up is closed by default (`signup_closed = true`).

Every later code change: run `deploy/deploy.sh` again.

## What it costs (rough, check the AWS calculator for your region)

t3.large running all month plus 80 GB of disks and the public address is in the region of 70 USD a month.
Stop paying with `terraform destroy` (this deletes the data disk too; keep a snapshot first if you want the data).

## Limits to know about

- One server: a crash or a replacement means a few minutes of downtime. Chroma allows one writer, so it cannot be scaled out.
- `JWT_SECRET` is stored in the Terraform state file (local by default). Keep `terraform.tfstate` private.
- A changed `docker-compose.yml`, `Caddyfile` or `user_data.sh.tftpl` replaces the instance on the next `apply`
  (data disk and address carry over).
- The default `<ip>.nip.io` name is a shared free service; use your own domain (`domain = "..."`) for anything lasting.

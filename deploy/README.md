# Deploying to AWS

One EC2 instance runs the containers in `docker-compose.yml` (app, Qdrant, Caddy for HTTPS). Ollama (embeddings) runs on the instance itself, installed by `user_data`, with its models on the data disk.
Terraform builds everything around it. All data lives on a separate encrypted disk, snapshotted nightly.

## Try it locally first

Ollama is not in compose: install it on your machine and pull the embedding model first (`ollama pull nomic-embed-text:v1.5`). On Linux it must listen beyond 127.0.0.1 so the container can reach it. Ollama has no authentication, so bind it to Docker's bridge address, not to every interface: set `OLLAMA_HOST=172.17.0.1:11434` for the Ollama service (check the address with `ip -4 addr show docker0`), and use the same variable for `ollama pull`. Everything else on your machine that uses Ollama then needs it too, including the app run without Docker and `pytest -m integration`, because their default is 127.0.0.1. Make the Ollama service start after Docker (`After=docker.service`), or the bridge address may not exist yet after a reboot. `0.0.0.0` also works, but then anyone on your network can use it unless a firewall blocks port 11434. Docker Desktop (Windows, Mac) needs nothing extra.
```
echo "JWT_SECRET=$(python -c 'import secrets; print(secrets.token_urlsafe(48))')" > .env
echo "QDRANT_API_KEY=$(python -c 'import secrets; print(secrets.token_urlsafe(48))')" >> .env   # compose refuses to start without it
echo "DEEPSEEK_API_KEY=sk-..." >> .env
docker compose up --build        # then open http://localhost
```
Data goes to `./data/`. The first start downloads the reranker and (on the first upload) Docling's models. The embedding model is not downloaded for you: pull it yourself, as above.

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

Every later code change: run `deploy/deploy.sh` again. Each run also pulls the embedding model; if that fails, the run still succeeds and prints a `WARNING` at the end of the server output.

## What it costs (rough, check the AWS calculator for your region)

t3.large running all month plus 80 GB of disks and the public address is in the region of 70 USD a month.
Stop paying with `terraform destroy` (this deletes the data disk too; keep a snapshot first if you want the data).

## Qdrant (optional vector database)

The stack also starts a `qdrant` container (a vector database written in Rust). It is **not used** until you switch to it: `vector_backend` defaults to `chroma`, so an upgrade changes nothing for your users.

- Only the app talks to it, over plain REST/HTTP on port 6333 inside the compose network. No port is published. The app sends an API key (`QDRANT_API_KEY`) that Terraform generates and keeps in SSM (`/rag-one-shot/qdrant-api-key`), like the JWT secret. There is no TLS inside the host; add it before Qdrant ever runs on another machine.
- Its data lives in `/data/qdrant` on the data disk.
- To switch: stop the app, copy the data with `python -m backend.migrate_to_qdrant` (it needs `QDRANT_URL` and `QDRANT_API_KEY`, only reads Chroma, copies the stored vectors without embedding again, and is safe to run twice; it prints the chunk counts per collection), set `vector_backend = "qdrant"` and `apply`. Switching before the copy leaves users with empty libraries until you switch back.
- Checked on a real server (Docker Desktop on Windows, `qdrant/qdrant:v1.20.2`): a missing or wrong key gets 401 and the right key works; `/readyz` answers without a key (so the app's `/ready` uses an authenticated call instead); data survives deleting and recreating the container when a volume is mounted; the compose service starts with the key and publishes no port; the store contract passes; six writers creating the same new collection at once all succeed (the first version failed 4 of 6 with a 500 until writes were retried).
- Not checked: an EBS snapshot restoring Qdrant cleanly, its memory use on a small instance, a Linux host, and `terraform apply`.

## Limits to know about

- On the server, Ollama has no authentication and listens only on Docker's bridge address (`172.17.0.1:11434`), so containers and processes on the server can still use it. The `ollama` command defaults to 127.0.0.1: on the server run it as `OLLAMA_HOST=172.17.0.1:11434 ollama list`. The security group opens web ports only; do not add a rule that opens 11434.
- Ollama is installed on first boot only, as the last step. If the install fails, the rest of the server is set up but nothing retries it: read `/var/log/rag-setup.log`, then repair it on the server or replace the instance.
- First boot runs Ollama's install script from `ollama.com` as root. The Ollama version is pinned, but the script is not, and this setup verifies no checksum.
- One server: a crash or a replacement means a few minutes of downtime. Chroma allows one writer, so it cannot be scaled out. Qdrant removes that limit for the database only: the app itself still has to run as one process (upload jobs and the ingest lock live in memory).
- `JWT_SECRET` and the Qdrant API key are stored in the Terraform state file (local by default). Keep `terraform.tfstate` private.
- A changed `docker-compose.yml`, `Caddyfile` or `user_data.sh.tftpl` replaces the instance on the next `apply`
  (data disk and address carry over).
- The default `<ip>.nip.io` name is a shared free service; use your own domain (`domain = "..."`) for anything lasting.

# Deployment strategy: Oracle Cloud Always Free

How rag-one-shot is hosted for public use at **$0 a month**, why this setup was chosen over the
alternatives, what must change in the repo before launch, and the steps to stand it up.

Status: **plan, not yet deployed.** Items marked *untested* have not been run on Oracle.

## 1. Decision

One Oracle Cloud Always Free ARM VM runs the whole app: the FastAPI backend, the static UI it already
serves, and Ollama for embeddings. Caddy terminates HTTPS. The domain name is a free DuckDNS subdomain.

```
Browser ──HTTPS──► yourname.duckdns.org  (DuckDNS: name → VM's public IP)
                        │
          Oracle VM (Ubuntu 24.04, ARM, 2 OCPU, 12 GB)
          ┌─────────────┴───────────────────────────────────────────┐
          │ Caddy :80/:443   Let's Encrypt cert, upload size cap   │
          │   └─► app :8000  FastAPI, one worker:                   │
          │                  UI files + API + Docling + reranker    │
          │         └─► Ollama 172.17.0.1:11434  (embeddings)       │
          │ qdrant           started by compose, unused (Chroma)    │
          │ /data            block volume: SQLite, Chroma, PDFs     │
          └─────────────────────────────────────────────────────────┘
                        │
                        └─► DeepSeek API (answers; the only paid part)
```

This is the existing `docker-compose.yml` stack, the same one the AWS setup in
[deploy/README.md](../deploy/README.md) runs, on a different machine. No application code changes for
the move; three small repo changes are needed before launch (section 4).

## 2. Requirements that shaped it

- **$0 hosting.** Pay-per-use model calls are accepted; a monthly hosting bill is not.
- **Public, but controlled.** Strangers may request access; an admin approves each account.
- **Runs the app as it is.** The backend needs torch (TinyBERT reranker), Docling (PDF parsing) and an
  embedding model in memory. That is several GB of RAM, which rules out every small free tier.
- **One process.** Chroma allows one writer, and the ingest lock and upload jobs live in memory, so
  the app cannot be split across workers or machines.

## 3. Options considered

| Option | Verdict | Why |
|---|---|---|
| **Oracle Always Free, single VM** | **Chosen** | 12 GB RAM is enough; $0; public IP; reuses the compose stack |
| Railway | Rejected | Hobby is $5/month plus usage ($10/GB RAM/month); free tier is 0.5 GB per service |
| Render free / Vercel Hobby functions | Rejected | 512 MB–2 GB; cannot hold torch + Docling |
| Vercel (UI) + Oracle (API) | Rejected | Gains only a nicer URL. Needs a same-origin rewrite or login breaks (refresh cookie is `SameSite=Strict`, `Path=/auth`); adds proxy limits to uploads and streaming; two deploys to keep in step |
| Own PC + Cloudflare Tunnel | Fallback | Works ([deploy-cloudflare-tunnel.md](deploy-cloudflare-tunnel.md)), but needs a paid domain (~$11/yr), and downtime whenever the PC sleeps; strangers' PDFs are parsed on a personal machine |
| Own PC + Tailscale Funnel | Fallback | $0 and a stable `ts.net` URL, same PC drawbacks, no edge protection |
| AWS (existing Terraform) | Rejected for now | Works and is tested, about 70 USD/month |

## 4. Required before launch

These are blockers. Each is a small change; none is done yet.

1. **Pass the access and spend settings into the container.** `docker-compose.yml` forwards
   `SIGNUP_CLOSED` (default `false`, which means **open sign-up**) but not `REGISTRATION_MODE`,
   `QUOTA_CHATS_PER_DAY`, `QUOTA_UPLOADS_PER_DAY` or `RATE_LIMIT_*`. Setting those in `.env` today has
   no effect inside the container. Add them to the `app` service's `environment:`, with
   `REGISTRATION_MODE` defaulting to `off` so a missing value fails closed.
2. **Merge the rate limiter** (branch `integration/rate-limit`). With no Cloudflare in front, the
   in-app per-address limits are the only request limit. Caddy is already the only trusted proxy
   (`FORWARDED_ALLOW_IPS: 172.29.250.2`), so limits key on the real visitor address.
3. **Cap storage per user.** Today only uploads per day are capped. 30 uploads/day × 50 MB for each
   approved user can fill the 200 GB free allowance. Add a per-user total (documents or bytes), and lower
   the upload size for this host.

Recommended, not blocking: an admin screen for approving accounts. Today approval is an API call
(section 7).

## 5. Capacity

Oracle's Always Free allowance (from Oracle's
[Always Free Resources](https://docs.oracle.com/en-us/iaas/Content/FreeTier/resourceref.htm) page):

| Resource | Allowance | Planned use |
|---|---|---|
| Ampere A1 compute | 2 OCPU, 12 GB RAM total | one VM, all of it |
| Block storage | 200 GB total, boot + block | 50 GB boot + 100 GB data volume |
| Volume backups | 5 | manual data-volume backups |
| Outbound data | 10 TB/month | far above need |

Fit, estimated (*untested on ARM*):

- **RAM:** app with torch, reranker and Docling, plus Ollama with `nomic-embed-text`, plus Caddy and
  Qdrant should stay well under 12 GB. Measure after the first PDF upload: `docker stats`, `free -h`.
- **CPU:** chat is light (the model runs at DeepSeek). PDF parsing is the heavy part, and two ARM cores
  make Docling slow on long papers, likely minutes per document. Keep upload quotas low.
- **ARM builds:** `uv.lock` has `linux aarch64` wheels for `torch 2.15.0+cpu` and `docling-parse` on
  Python 3.13; `python:3.13-slim`, `caddy:2` and `qdrant/qdrant` publish arm64 images. The image is
  built on the VM itself. `deploy/deploy.sh` (build on x86, push to ECR) does not apply.

## 6. Risks and limits

| Risk | Impact | Mitigation |
|---|---|---|
| "Out of host capacity" when creating the VM | Cannot start | Retry other availability domains / later; pay-as-you-go accounts get capacity more easily |
| Idle reclamation: Oracle may stop a VM whose CPU, network **and** memory stay under 20% for 7 days | Downtime | The loaded app should hold more than 2.4 GB (20% of 12 GB), so memory alone keeps it from counting as idle (*verify after launch*). A stopped VM can be restarted |
| Home region is fixed at sign-up | Free VMs only there | Pick a region close to users, not the busiest one |
| One VM, no redundancy | Crash or reboot = downtime | Compose `restart: unless-stopped`; Docker enabled at boot |
| No edge WAF or DDoS shield | Floods reach the VM | In-app rate limits + quotas + approval mode; Cloudflare in front later if needed |
| Untrusted PDFs are parsed on the server | A parser bug is exposure | Container runs as a non-root user; the VM holds nothing else; only approved users can upload |
| DeepSeek spend | The one real cost | Per-user daily chat quota × number of approved users is the ceiling; set a spending limit at DeepSeek |
| DuckDNS is a free third party | Name may stop resolving | Name is replaceable; switch `DOMAIN` and DNS, nothing else changes |
| Upgrading to pay-as-you-go | Usage above free limits is billed | Set an Oracle budget alert at $1 |

## 7. Setup

### 7.1 Oracle account and VM

1. Sign up at Oracle Cloud. A card is required for identity verification; Always Free use is not
   charged. Choose the **home region** carefully: it cannot be changed.
2. Create the instance: **Compute → Instances → Create**.
   - Image: **Ubuntu 24.04** (aarch64). Shape: **VM.Standard.A1.Flex**, 2 OCPU, 12 GB.
   - Networking: create a VCN with a public subnet; **assign a public IPv4 address**.
   - Add your SSH public key. Boot volume: 50 GB.
3. Create a **block volume** of 100 GB in the same availability domain, attach it to the instance
   (paravirtualized), then format and mount it at `/data` with an `/etc/fstab` entry using `nofail`.
4. Open the ports in two places. Both are needed:
   - **VCN security list**: ingress TCP 80 and 443 from `0.0.0.0/0` (22 is already there).
   - **On the VM**: Oracle's Ubuntu images ship iptables rules that reject everything except SSH.
     ```bash
     sudo iptables -I INPUT -p tcp -m multiport --dports 80,443 -m conntrack --ctstate NEW -j ACCEPT
     sudo netfilter-persistent save
     ```
5. **Billing → Budgets**: create a $1 budget with an email alert.

### 7.2 DuckDNS

Sign in at duckdns.org, create `yourname`, and set its IP to the VM's public IPv4. Caddy will get a
Let's Encrypt certificate for `yourname.duckdns.org` over port 80 by itself.

### 7.3 Software on the VM

```bash
sudo apt update && sudo apt install -y docker.io docker-compose-v2 git
sudo systemctl enable --now docker
sudo usermod -aG docker $USER          # log out and back in

curl -fsSL https://ollama.com/install.sh | sh
```

Ollama has no authentication. Bind it to Docker's bridge address only, start it after Docker, and keep
its models on the data volume:

```bash
sudo mkdir -p /data/ollama && sudo chown ollama:ollama /data/ollama
sudo systemctl edit ollama
#   [Unit]
#   After=docker.service
#   [Service]
#   Environment=OLLAMA_HOST=172.17.0.1:11434
#   Environment=OLLAMA_MODELS=/data/ollama
sudo systemctl restart ollama
OLLAMA_HOST=172.17.0.1:11434 ollama pull nomic-embed-text:v1.5
```

Never open 11434 in the security list.

### 7.4 The app

The repo is private: clone with a read-only **deploy key** (GitHub → repo → Settings → Deploy keys).

```bash
git clone git@github.com:Atharva01/rag-one-shot.git ~/app && cd ~/app
sudo mkdir -p /data/app /data/caddy /data/qdrant && sudo chown 1000:1000 /data/app
```

`.env` in the repo root (never committed):

```ini
DOMAIN=yourname.duckdns.org
DATA_ROOT=/data
JWT_SECRET=<python -c "import secrets; print(secrets.token_urlsafe(48))">
QDRANT_API_KEY=<another 48+ random characters>
DEEPSEEK_API_KEY=sk-...
REGISTRATION_MODE=approval     # needs section 4 item 1, or it is ignored
QUOTA_CHATS_PER_DAY=30
QUOTA_UPLOADS_PER_DAY=5
MAX_UPLOAD_MB=20
```

Start it and create the admin account:

```bash
docker compose up -d --build        # first build on 2 ARM cores takes a while
docker compose exec app python -m backend.create_user <name> --admin
```

### 7.5 Verify

1. `curl -sI https://yourname.duckdns.org/login` returns 200 with a valid certificate.
2. Log in from a phone on mobile data. Check that the refresh cookie is `Secure`.
3. The app's log line for that request shows your real public IP, not Caddy's address:
   `docker compose logs app | grep client=`.
4. Upload one PDF and ask a question. The answer streams token by token.
5. Record `docker stats` (RAM) and the time the PDF took to process. Those are the numbers that decide
   the quotas.
6. Sign up as a second user and confirm the account waits for approval.

## 8. Operating it

**Approving accounts.** New sign-ups are `pending` until an admin activates them. There is no admin
screen yet; use the API as the admin:

```bash
curl -s -H "Authorization: Bearer <admin access token>" https://yourname.duckdns.org/admin/users
curl -s -X PATCH -H "Authorization: Bearer <token>" -H "Content-Type: application/json" \
     -d '{"status":"active"}' https://yourname.duckdns.org/admin/users/<id>
```

At most `MAX_PENDING` (default 50) accounts can wait at once; further sign-ups get 503.

**Deploying a change.**

```bash
cd ~/app && git pull && docker compose up -d --build
```

**Backups.** Everything that matters is on the `/data` volume: `app.db`, `agent_state.db`,
`chroma_db/`, the PDFs, the Ollama models and Caddy's certificates. For a consistent copy, stop the app
first (`docker compose stop app`), take a block-volume backup in the Oracle console, then start it
again. Only 5 backups are free: delete the oldest before taking a sixth.

**Watching it.**
- `docker compose ps` / `docker compose logs -f app`
- `/metrics` needs an admin token; `/health` and `/ready` are open.
- The Oracle budget alert and DeepSeek's usage page cover spend.

## 9. Moving off it later

Everything lives in `/data` plus `.env`, so the stack can be moved to any Linux host with Docker:
another Oracle region, the AWS Terraform setup, or a paid VM. Restore the data volume, copy `.env`,
point the DNS name at the new IP and run `docker compose up -d --build`. A real domain can replace
DuckDNS at any time by changing `DOMAIN`.

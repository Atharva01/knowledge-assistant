# Deploying from a local PC with Cloudflare Tunnel

Serves the whole app from your own machine with no inbound port, no public IP and no static
address. `cloudflared` dials out to Cloudflare, and visitors reach the origin through that tunnel.

```
Internet → Cloudflare edge (TLS, WAF, rate limiting)
         → outbound tunnel (cloudflared on the PC)
         → http://127.0.0.1:8000   (uvicorn, one worker)
```

This replaces the AWS setup in [deploy/README.md](../deploy/README.md) for a personal
deployment. It is not a substitute for a real host when availability matters: the PC sleeping,
rebooting or losing its connection is downtime for every visitor.

## What changes compared with the AWS setup

| Concern | AWS compose | Local + Cloudflare Tunnel |
|---|---|---|
| TLS | Caddy + Let's Encrypt | Cloudflare edge (origin stays plain HTTP on loopback) |
| Public address | Elastic IP | none; the tunnel is outbound-only |
| Upload cap | Caddy `request_body max_size` | the app's own `CapUploadSize` middleware (413) |
| Real client IP | Caddy + `FORWARDED_ALLOW_IPS` | Cloudflare's `X-Forwarded-For`, trusted by uvicorn |
| Direct-to-origin access | security group on the public IP | none: the tunnel is outbound-only, so there is no IP to bypass to |
| Rate limiting | app quotas only | Cloudflare rate limit rule + app quotas |
| Process layout | 3 containers | one `uvicorn` process |

Two things already work and need no change:

- **Real client addresses.** uvicorn's `ProxyHeadersMiddleware` rewrites both the client and the
  scheme from `X-Forwarded-For` / `X-Forwarded-Proto` when the peer is trusted. It reads the
  **rightmost untrusted** entry, and Cloudflare appends to the list, so a forged
  `X-Forwarded-For` from the visitor cannot displace the real address: the per-IP lockout and the
  rate limiter in `backend/ratelimit.py` key on the visitor, not on `127.0.0.1`. **If this were
  broken, one attacker's failures would lock every user out.** Never set `FORWARDED_ALLOW_IPS="*"`:
  that branch trusts the *leftmost*, client-controlled entry, and spoofing becomes possible.
- **Secure refresh cookie.** Because the scheme arrives as `https`,
  `set_refresh_cookie()` marks the cookie `Secure` on its own.

> **Do not set `COOKIE_SECURE=true`.** It is redundant behind the tunnel (the scheme is already
> https) and it breaks local `http://127.0.0.1:8000` testing.

## Choose the process layout

Run **bare `uvicorn` on the host**, one worker:

- Docker Desktop on Windows reserves roughly 1–2 GB for its WSL2 VM before the app starts, to run
  what is a single Python process here.
- The app is I/O-bound on small files (`chroma_db/`, `agent_state.db`, `app.db`, `docs/`). Those
  writes are native on NTFS and cross a VM filesystem boundary in a container.
- A container adds no isolation that matters: Chroma takes one writer, the ingest lock and pause
  state live in memory, and the app must be a single process either way.

Never pass `--workers` above 1. Two workers load torch and Docling twice, split the in-memory
ingest lock, and write the same Chroma folder concurrently.

Ollama still runs locally unless the hosted-provider branch is merged (`EMBED_PROVIDER=sarvam`),
which removes its 1–2 GB resident footprint. The cross-encoder reranker runs locally either way and
still needs torch.

## Prerequisites

- A domain whose DNS is on Cloudflare (the free plan is enough).
- `cloudflared` on the PC (`winget install --id Cloudflare.cloudflared`).
- The repo's venv is current: `uv sync`.

## 1. Create the tunnel

```powershell
cloudflared tunnel login                       # opens the browser; authorises a zone
cloudflared tunnel create rag-one-shot         # writes <uuid>.json into %USERPROFILE%\.cloudflared
cloudflared tunnel route dns rag-one-shot rag.example.com
```

Note the tunnel UUID: it goes in the config below.

## 2. `config.yml`

Write `%USERPROFILE%\.cloudflared\config.yml`:

```yaml
tunnel: <uuid>
credentials-file: C:\Users\<you>\.cloudflared\<uuid>.json
ingress:
  - hostname: rag.example.com
    service: http://127.0.0.1:8000
  - service: http_status:404
logfile: C:\Cloudflared\cloudflared.log
```

The catch-all `http_status:404` is required — `cloudflared` refuses to start without a terminal
rule. The app does not validate the `Host` header, so the public hostname needs no allowlist.

Check the file before starting anything: `cloudflared tunnel ingress validate`.

Two origin defaults are already right for this app, so leave them alone: `disableChunkedEncoding`
stays `false` (chunked transfer is what keeps the `/chat` stream flowing), and `http2Origin` stays
`false` (it requires HTTPS to the origin; the loopback hop is plain HTTP).

## 3. Run it as a service (Windows)

`cloudflared` must outlive your login session:

```powershell
cloudflared service install
```

**Windows gotcha:** the service runs as `LocalSystem`, so it reads
`C:\Windows\System32\config\systemprofile\.cloudflared\config.yml` — not `%USERPROFILE%`. That is
the path Cloudflare's own Windows guide uses. If it starts and immediately exits, copy both files
there and retry:

```powershell
$dst = 'C:\Windows\System32\config\systemprofile\.cloudflared'
New-Item -ItemType Directory -Force $dst | Out-Null
Copy-Item "$env:USERPROFILE\.cloudflared\config.yml", "$env:USERPROFILE\.cloudflared\<uuid>.json" $dst
Restart-Service cloudflared
```

The service only needs `config.yml` and the tunnel's credentials `.json`; `cert.pem` matters for
`tunnel create` / `route dns` from your own account, not for serving.

Check it with `cloudflared tunnel info rag-one-shot` and
`Get-Service cloudflared | Select-Object Status`.

If UDP 7844 is blocked on your network the tunnel silently degrades; add `protocol: http2` at the
top level of `config.yml` to force the TCP path.

## 4. Run the app

Bind to loopback only, so the app is reachable by the tunnel and nothing else on your LAN:

```powershell
# The data already lives in the repo root (app.db, agent_state.db, chroma_db/, docs/).
# Either leave DATA_DIR unset and always start from the repo root...
uv run uvicorn backend.main:app --host 127.0.0.1 --port 8000

# ...or set it to the repo root explicitly, which a service with no useful working directory needs.
# Pointing it anywhere else starts an EMPTY install: new users, new threads, an empty library.
$env:DATA_DIR = 'D:\rag-one-shot'
$env:HF_HOME = 'D:\rag-one-shot-data\hf'   # model cache; not covered by DATA_DIR
uv run uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

`DATA_DIR` covers `app.db`, `agent_state.db`, `chroma_db/` and `docs/`. `HF_HOME` is separate:
only the Docker image sets it, so without it the reranker and Docling models land in
`%USERPROFILE%\.cache\huggingface` and a cache clean re-downloads several hundred MB.

To start it at boot, wrap the same command in a Scheduled Task (trigger: at log on, *Run with
highest privileges*, action: `.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host
127.0.0.1 --port 8000` with *Start in* = the repo root).

## 5. `.env`

```ini
JWT_SECRET=<48+ random characters>       # the server refuses to start without it
DEEPSEEK_API_KEY=<key>                    # answers (default provider)
REGISTRATION_MODE=off                     # strangers must not sign up and spend your credits
QUOTA_CHATS_PER_DAY=50
QUOTA_UPLOADS_PER_DAY=10
MAX_UPLOAD_MB=50                          # under Cloudflare's 100 MB proxied-body limit
# RATE_LIMIT_*_PER_MINUTE: the in-app limiter's defaults are fine; see the README
# COOKIE_SECURE: leave unset, see above
```

If the branch that adds hosted providers is merged (`EMBED_PROVIDER=sarvam`, `LLM_PROVIDER=sarvam`
with `SARVAM_API_KEY`), you can drop Ollama entirely and keep only the Sarvam key. Until then the
defaults are local Ollama embeddings plus DeepSeek answers, and `ollama pull
nomic-embed-text:v1.5` is a prerequisite.

Create your own account once: `python -m backend.create_user <name> --admin`.

## 6. Cloudflare dashboard

- **Security → Bots → Bot Fight Mode: off.** It challenges `POST /auth/login` and breaks the
  login form.
- **Speed → Optimization → Rocket Loader: off.** It rewrites `backend/static/app.js` loading.
- **Security → WAF → Rate limiting rules** (one rule on the free plan): expression
  `(http.request.uri.path eq "/auth/login" or http.request.uri.path eq "/auth/signup" or http.request.uri.path eq "/chat")`,
  10 requests per minute per IP, action *Block*, 60 s timeout.
  Keep it as the outer wall (`backend/ratelimit.py` already limits these paths per bucket, but the edge
  refuses a flood before it costs you a request — and before it reaches the app's memory).
- **Block the probes at the edge**, so `/ready` and `/metrics` are not public:
  `(http.request.uri.path eq "/ready" or http.request.uri.path eq "/metrics")` → *Block*.
  Both are unauthenticated by design; `/ready` leaks only `ok`/`fail`, `/metrics` needs an admin
  token, but neither needs to be reachable from the internet.
- Optional, strongest: **Zero Trust → Access → Application** on the hostname with an email policy.
  Then only your identity reaches the origin. Any non-browser client would need a service token.

## 7. Verification

```powershell
curl.exe -sI https://rag.example.com/login          # 200, server: cloudflare
curl.exe -s  https://rag.example.com/health         # {"status":"ok"}
```

Then check from a different network (phone on mobile data, not the same Wi-Fi):

1. Log in. Confirm the refresh cookie is `Secure` (DevTools → Application → Cookies) — this proves
   `X-Forwarded-Proto` reached uvicorn.
2. Read the app's log line for one request: `client=<your real public IP>`. If it shows
   `127.0.0.1`, `FORWARDED_ALLOW_IPS` is wrong and the per-IP lockout is now global.
3. Upload a PDF and ask a question. The answer should stream in token by token, not appear at once
   (see section 8 for what to do if it does not).

## 8. Limits and risks

- **Time to first byte is 125 s.** Cloudflare's Proxy Read Timeout closes the request with a `524` if the
  origin has not started responding in that time (Proxy Idle Timeout is 900 s, so an active stream is
  not cut). `/chat` is fine: it streams and the first event leaves immediately. `/ask` is one blocking
  model call, so a slow answer becomes a `524`. With a tunnel two layers apply and the shorter wins
  (this one, and cloudflared's `connectTimeout` 30 s).
- **SSE needs no special headers here.** cloudflared's `disableChunkedEncoding` defaults to `false`,
  so responses are chunked and flushed as they are produced; `text/event-stream` is not compressed.
  `X-Accel-Buffering` is an nginx header and is ignored by cloudflared. If answers do appear in one
  lump, the cheap insurance is `Cache-Control: no-transform` on the `/chat` response:

  ```python
  return StreamingResponse(events(), media_type=encoder.get_content_type(),
                           headers={"Cache-Control": "no-transform"})
  ```

  This was **not** applied as part of this runbook; treat it as the fix if the symptom appears.
- **PC sleep is downtime.** Set the power plan to never sleep and disable USB selective suspend.
  Visitors get Cloudflare error `1033` while the tunnel is down.
- **Upstream bandwidth is the upload ceiling.** A 50 MB PDF over a 20 Mbit/s uplink takes ~20 s
  before ingest even starts.
- **The app enforces its own per-route limits.** Cloudflare gives one rule for the whole zone, so
  `backend/ratelimit.py` keeps a token bucket per client address for `auth`, `chat`, `upload` and
  everything else (`RATE_LIMIT_*_PER_MINUTE`, all in `.env`). The edge rule is the cheap first line;
  the app rule is what still works if a request reaches the origin.
- **The app still enforces its own quota.** Cloudflare rate limiting is the outer wall; the
  `QUOTA_*` values and `REGISTRATION_MODE=off` are the inner one.
- **`.env` must stay out of git.** It already is.

## 9. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| Cloudflare `1033` | tunnel not running, or the service failed to start | `Get-Service cloudflared`; check the systemprofile copy of the config |
| Cloudflare `502` | tunnel up, app not listening on 8000 | start uvicorn; `curl http://127.0.0.1:8000/health` |
| Cloudflare `524` on `/ask` | no byte of the answer within 125 s | lower `LLM_MAX_TOKENS`, or use `/chat`, which streams |
| Everyone locked out after one attacker | `FORWARDED_ALLOW_IPS` does not trust cloudflared | the bad login's log line shows `client=127.0.0.1`; set `FORWARDED_ALLOW_IPS` to cloudflared's address |
| Cookie never set, login loops | `COOKIE_SECURE=true` over plain HTTP | unset it; the tunnel's `X-Forwarded-Proto` already gives `https` |
| Login form reloads to itself | Bot Fight Mode challenging the POST | turn Bot Fight Mode off |
| `429 Too many requests` from the app, with `Retry-After` | the in-app limiter (`backend/ratelimit.py`) | wait; raise `RATE_LIMIT_*_PER_MINUTE`, or set `RATE_LIMIT_ENABLED=false` |
| Answer appears all at once | edge buffering the SSE stream | add `Cache-Control: no-transform` to the `/chat` response |

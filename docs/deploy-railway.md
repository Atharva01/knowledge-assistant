# Deploying to Railway

One Railway service runs the image built from the `Dockerfile`, with one volume at `/data` (Chroma, SQLite, PDFs, model files). Railway terminates HTTPS and gives the service a `*.up.railway.app` address. Embeddings and reranking are Voyage AI, answers are DeepSeek, so the service needs no GPU and no Ollama.

**Status: the config here has not been built or run on Railway.** The Docker build, the Linux build of `docling-rs`, and the entrypoint were not tested (no Docker daemon was available when this was written). Do the local check first.

## Test the image locally first
```
docker build -t rag-railway .   # no extras: no torch
docker run --rm -p 8000:8000 -v rag-data:/data --env-file .env \
  -e PDF_ENGINE=docling-rs -e EMBED_PROVIDER=voyage -e RERANK_PROVIDER=voyage rag-railway
```
Check that `/health` answers, that the log later says `docling.rs models downloaded`, and that one PDF uploads and answers.

## Set up
1. New project, deploy from the GitHub repo. `railway.json` sets the Dockerfile build, `/health` as the health check, and one replica.
2. Add a **volume** to the service, mount path `/data`. Never raise replicas above 1 (Chroma has one writer; the upload lock is in memory).
3. Variables:

| Variable | Value |
|---|---|
| `PDF_ENGINE` | `docling-rs` |
| `EMBED_PROVIDER`, `RERANK_PROVIDER` | `voyage` |
| `VOYAGE_API_KEY`, `DEEPSEEK_API_KEY` | your keys (Railway secrets, never the repo) |
| `JWT_SECRET` | 48+ random characters |
| `REGISTRATION_MODE` | `approval` (or `off` and create users with `python -m backend.create_user`). With Google sign-in, the recommended value is `open` together with `MAX_USERS`. New Google accounts follow the mode: `open` = active at once, `approval` = pending, `off` = existing users only |
| `GOOGLE_CLIENT_ID` | Public OAuth client id from Google Cloud Console. When set, the login page shows the Google button and password sign-up is closed. See [Google sign-in](#google-sign-in) |
| `MAX_USERS` | Most non-admin accounts that may exist, e.g. `50`. `0` = no cap |
| `QUOTA_CHATS_PER_DAY`, `QUOTA_UPLOADS_PER_DAY`, `MAX_UPLOAD_MB` | e.g. `50`, `5`, `20` |
| `FORWARDED_ALLOW_IPS` | `*` (Railway's proxy addresses are not fixed) |
| `LOG_LEVEL` | `INFO` |
4. Settings: **spend limit** on the project, so abuse cannot run up a bill.
5. Generate the public domain. Open it, register, then approve yourself: `PATCH /admin/users/{id}` with `{"status":"active"}`, or run `python -m backend.create_user` in the Railway shell.

## Google sign-in
Optional. Users sign in with their Google account and no password.

1. Open Google Cloud Console > **APIs & Services** > **Credentials** > **Create credentials** > **OAuth client ID**. Set the type to **Web application**.
2. Under **Authorized JavaScript origins** add:

   | Origin | When |
   |---|---|
   | `https://<your-app>.up.railway.app` | Railway deploy |
   | `http://localhost:8000` | Local runs |

   No redirect URI is needed. The button uses the ID-token popup flow. No client secret is used or stored.
3. **OAuth consent screen**: user type **External**. Scopes: only `openid`, `email`, `profile`. Click **Publish app** so the status reads **In production**. While it says **Testing**, only listed test users (max 100) can sign in. Basic scopes need no Google verification.
4. Copy the **Client ID** (ends in `.apps.googleusercontent.com`). It is public, not a secret. Put it in the Railway variable `GOOGLE_CLIENT_ID` and redeploy.

### How it behaves
- The server verifies each token: signature, audience, issuer, expiry, verified email, and a signed nonce (valid 5 minutes, not single-use: someone who captures a token and its nonce can replay them until it expires).
- Accounts are keyed on Google's user id, never on the email.
- Google users are always plain users, never admin.
- Password login stays for admins and existing users.
- The first admin is still made with `python -m backend.create_user <name> --admin`.
- Admins can disable an account with `python -m backend.manage_user <name> --disable`.
- Once `MAX_USERS` accounts exist, new sign-ups are refused with "sign-up is full".

## Vercel front end (optional)
Vercel serves the UI from `backend/static` and forwards API calls to Railway (`backend/static/vercel.json`), so the browser sees one origin and the login cookie keeps working. **Not yet run on Vercel.**

1. Deploy Railway first and copy its domain.
2. In `vercel.json`, replace every `api.invalid` with that domain. Commit.
3. Vercel: new project from the GitHub repo, **Root Directory** `backend/static`, framework preset **Other**, no build command.
4. Check on the Vercel address:
   - Log in, reload after 15 minutes: you stay logged in.
   - Upload a PDF near `MAX_UPLOAD_MB`. Vercel documents no body limit for forwarded requests.
   - Ask a long question. The answer should stream word by word. Vercel cuts a forwarded request at 120 seconds, and does not say whether that covers a stream that is still sending.
   - Sign in wrongly from two networks and check the audit log shows each real address. If it shows the same Vercel address for both, all users share one rate limit.
   - Log out, then reload: you are logged out (`POST /auth/logout` returns 204 and the refresh cookie, `Path=/auth`, is cleared).
   - Through the Vercel address, send a request with a made-up `X-Forwarded-For: 1.2.3.4` and check the audit log shows your real address, not `1.2.3.4`. If it shows the fake one, per-address lockout and rate limits can be dodged.
   - Until step 2 is done every API call fails with a DNS error: `api.invalid` is a placeholder.

The Railway domain stays public, so the address check below still applies to requests that skip Vercel.

## After the first deploy
- **Models:** the first start downloads about 1.5 GB for docling-rs in the background onto the volume. Uploads fail until the log shows `docling.rs models downloaded`; later deploys skip it.
- **Client address:** with `FORWARDED_ALLOW_IPS=*` uvicorn trusts the first `X-Forwarded-For` entry. Send a request with a made-up `X-Forwarded-For: 1.2.3.4` and check the audit log shows your real address, not `1.2.3.4`. If it shows the fake one, Railway is not overwriting the header and per-address login lockout and rate limits can be dodged: tell me before opening sign-up.
- **Backups:** assume the volume has none. Copy `/data` somewhere else on a schedule.
- **Cost:** Railway bills CPU and memory by use. A docling-rs upload peaks near 2.2 GB, so allow one upload at a time.
- **Switching models later:** vectors from one embedding model cannot be searched with another. After changing `EMBED_PROVIDER` or `EMBED_MODEL`, re-embed (script not written yet).

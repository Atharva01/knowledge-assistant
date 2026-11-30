# Decisions

One entry per decision that is not obvious from the code: what was decided, why, what else was considered, and what would
make us revisit it. Newest at the bottom. Dates are when the decision was made.

## 1. The product is a research assistant over papers (2026-11-14)

**Context.** The project has been tested only on research papers. A second project (kb-assistant) targets an enterprise
knowledge base with per-group permissions, and the two overlap.

**Decision.** rag-one-shot is a research assistant: each user has a private library and asks questions about it. It is not an
enterprise or healthcare product and does not hold sensitive data.

**Alternatives.** Grow it into a permission-aware enterprise knowledge base (kb-assistant's direction).

**Revisit when** it must serve shared libraries or sensitive documents. That is a different product, not a feature of this one.

## 2. No group access control; SQLite and Chroma stay (2026-11-14)

**Context.** kb-assistant filters retrieval by group lists in one Postgres + pgvector table. That design exists to answer
"which groups may see this chunk". This project's isolation is simpler: one Chroma collection per user (`docs_u<id>`).

**Decision.** No groups, no ACL columns, no Postgres or pgvector. SQLAlchemy and Alembic stay, so a later move to Postgres
remains possible, but nothing here needs it.

**Alternatives.** pgvector per user (heavy for the benefit); one shared table with an owner filter (weaker isolation than
separate collections).

**Revisit when** a document must be shared between users, or one server can no longer hold all collections (Chroma allows one writer).

## 3. What was borrowed from kb-assistant, and what was not (2026-11-14)

**Borrowed, sparingly** (each is a separate pull request): upload size and type limits; daily per-user quotas; admin role,
account status and registration modes; short access tokens with rotating refresh tokens and a database-backed lockout;
persistent upload jobs; lint and type checks in CI; citation and groundedness metrics with a gate.

**Not borrowed:** group ACLs and Postgres (decision 2), the custom SQL migration runner (Alembic is enough), the hand-written
embedding client and chat-model wrapper (LangChain's are used), job leases and multiple workers (one worker is enough), and its
rule against tool-using agents (this project's agent is the point).

**Why.** "No compromise on functionality" for the agent harness, which is the stronger side of this project; kb-assistant is the
stronger side on backend hardening.

## 4. One server on AWS, built for the lowest cost (2026-11-14)

**Decision.** One EC2 instance runs the app, Ollama (embeddings) and Caddy (HTTPS) from one compose file. Terraform creates the
server, a separate encrypted data disk with nightly snapshots, the secrets in SSM Parameter Store, and a budget alert.

**Update (2026-11-29).** This replaces "from one compose file" above for Ollama: it now runs on the instance itself, installed by
`user_data`. The compose file runs the app, Qdrant and Caddy.

**Alternatives.** Vercel (cannot run the local models, long ingests or a persistent disk); ECS/Fargate, RDS, ALB and NAT
(each adds a fixed monthly cost this app does not need).

**Known limits.** One server means a few minutes of downtime on a crash or replacement; the JWT secret is in the Terraform
state. Terraform has been validated in CI but never planned or applied, and the Docker image has not been run.

**Revisit when** uptime matters more than cost.

## 5. Branch flow: one gateway into main (2026-11-14)

**Decision.** Pull requests that depend on each other are stacked and merge bottom-up into `integration/hardening`; only that
branch opens a pull request into `main` (enforced by a CI guard job). Merge commits, no squash or rebase, so a child's diff does
not change when its parent merges. Migration numbers are fixed by position in the stack.

**Why.** Several of these changes touch the same files and the same migration chain; reviewing and merging them one by one
straight to `main` would conflict and could leave `main` half-hardened.

## 6. MCP server and sub-agents are planned, not built (2026-11-14)

**Decision.** Neither is part of this hardening series. The first step toward an MCP server is making the tools take an explicit
owner instead of reading it from the run's config; sub-agents (researcher, verifier) should wait for a set of hard questions
that shows the single agent failing.

**Revisit when** the groundedness numbers from the evals show where the single agent falls short.

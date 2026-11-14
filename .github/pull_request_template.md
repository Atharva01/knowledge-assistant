## What and why

<!-- One concern per PR. -->

## Branch flow

- Base branch: <!-- the parent branch in the tree; only integration/* and hotfix/* may target main -->
- Parent PR: <!-- #number, or none -->
- Migration number: <!-- e.g. 0005, or none -->

## Checklist

- [ ] Tests added or updated, `uv run pytest` passes
- [ ] New settings are documented (environment variable and default)
- [ ] No exception text or secrets in API responses or logs
- [ ] Merge with a merge commit (no squash, no rebase)

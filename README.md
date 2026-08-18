# Lighter MM Bot — Sanitized Review Mirror

This repository is a sanitized, review-only snapshot of selected Lighter MM Bot files.

- The private repository is the authoritative source of truth.
- This mirror is not intended for deployment or live trading.
- Credentials, account configuration, runtime artifacts, and private history are intentionally absent.
- The snapshot may contain only the subset needed for independent code review.

## One-way review workflow

Allowed:

```text
PRIVATE authoritative repository
  -> sanitized export
PUBLIC review mirror
```

Not allowed:

```text
PUBLIC review mirror
  -> automatic merge
PRIVATE authoritative repository
```

Review findings must be implemented in the private repository first and then re-exported through a new sanitized snapshot.

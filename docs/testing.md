# Testing

| Suite | Location | Marker | Needs | Runs in CI |
|---|---|---|---|---|
| Unit | `tests/unit` | none | nothing | yes |
| Contract | `tests/contract` | none | nothing (SDKs mocked) | yes |
| Integration | `tests/integration` | `integration` | `docker compose up postgres qdrant redis` | not yet |
| Live | `tests/live` | `live` | real cloud credentials, **may cost money** | never by default |

```bash
uv run pytest                              # everything not skipped
uv run pytest -m "not integration and not live"
uv run pytest -m integration               # with docker compose services running
NEXUS_LIVE_TESTS=1 uv run pytest -m live   # opt-in; also needs provider credentials
```

## Isolation

`tests/conftest.py` clears every application environment variable before each test, and tests build settings with `load_settings(env_file=None)`. Your shell and `.env` never affect results. The live tests are skipped unless `NEXUS_LIVE_TESTS=1`.

## What is covered today (Phase 1)

- Configuration: only enabled providers are validated; missing values are named; `AI_MODEL` scoping; secrets never in repr or errors.
- API foundation: `/health`, request-id generation and echo (unsafe ids rejected), error envelope for app errors, 404, validation errors and unhandled errors (no internal details leaked), `Retry-After` on provider rate limits.

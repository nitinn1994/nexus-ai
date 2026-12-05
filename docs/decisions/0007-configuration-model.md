# ADR-0007: Configuration validates only active providers

- Status: Proposed
- Date: 2026-12-05

## Decision
`pydantic-settings` with nested settings per provider. `AI_PROVIDER` (the default chat provider), `ENABLED_PROVIDERS` (a list) and `EMBEDDING_PROVIDER` decide which provider settings are *required*. A model validator fails at startup with a clear message if an enabled provider is missing required settings. Settings for providers that aren't enabled are ignored. Model identifiers, endpoints and regions always come from the environment. Secrets are `SecretStr` and never logged. Cloud identity (IAM, ADC, Entra) is preferred over static keys.

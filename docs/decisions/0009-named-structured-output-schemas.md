# ADR-0009: Structured output uses named server-side schemas

- Status: Accepted (Phase 6)
- Date: 2026-12-07

## Context
`POST /api/v1/ai/structured` must return output that is validated against a schema. The client
could either send its own JSON Schema, or pick a schema that the server defines.

## Decision
Clients pass `schema_name`. Schemas are Pydantic models registered in
`app/services/structured_schemas.py`, and `GET /api/v1/ai/schemas` lists them with their
JSON Schemas. Every schema forbids extra properties (`additionalProperties: false`).

## Alternatives rejected
Client-supplied JSON Schema:
- Validating the output would need a new dependency (`jsonschema`), or a dynamic model built
  from an arbitrary schema.
- Each provider's strict mode accepts only part of JSON Schema (OpenAI strict, Bedrock
  `outputConfig`, Gemini `response_json_schema`), so many client schemas would fail differently
  on each provider.
- Clients could steer prompt size and cost through very large schemas.

## Consequences
+ Output is validated by the same Pydantic model on every provider, and the schemas are
  versioned with the code.
+ Schemas can be reviewed so they fit the subset every provider accepts.
− Adding a schema is a code change. If ad-hoc schemas are needed later, they can be added as a
  separate, opt-in endpoint with a size limit.

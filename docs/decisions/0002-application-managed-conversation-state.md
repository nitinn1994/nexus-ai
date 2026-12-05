# ADR-0002: Application-managed conversation state in PostgreSQL

- Status: Proposed
- Date: 2026-12-05

## Context
OpenAI (Responses `previous_response_id` / Conversations) and Azure can store conversation state on the server. Bedrock Converse and Vertex `generate_content` are stateless.

## Decision
Store history in PostgreSQL in the provider-neutral message format and send the trimmed history on every turn. Requests set `store=False` where the SDK supports it.

## Consequences
+ The same behavior on every provider. A conversation can continue on a different provider. Data stays in our database.
− More input tokens per turn than server-side state would use. Trimming (and summarizing later) is our job.

# ADR-0002: Application-managed conversation state in PostgreSQL

- Status: Accepted (implemented in Phase 7)
- Date: 2026-12-05, updated 2026-12-07

## Context
OpenAI (Responses `previous_response_id` / Conversations) and Azure can store conversation state on the server. Bedrock Converse and Vertex `generate_content` are stateless.

## Decision
Store history in PostgreSQL in the provider-neutral message format and send the trimmed history on every turn. Requests set `store=False` where the SDK supports it.

Implementation choices (Phase 7):
- **Storage:** `conversations` (system prompt, default provider, optional pinned model) and `messages` (one row per message, parts as JSONB in the neutral `Part` format, plus provider, model, finish reason and token usage on assistant rows). Provider round-trip data such as Gemini thought signatures lives inside the parts and is never returned by the API.
- **Write only on success:** a turn's user message and reply are stored together, in one transaction, after the model answered. A failed or interrupted turn (including a client disconnect mid-stream) stores nothing and can simply be retried. A new conversation is created with its first successful turn.
- **Ordering:** each conversation row has a `next_seq` counter. Appending reserves sequence numbers with one `UPDATE ... RETURNING`, which row-locks the conversation until commit, so concurrent turns never collide and each user message stays next to its reply. Concurrent turns don't see each other in their prompts.
- **Trimming:** the latest `CHAT_HISTORY_MAX_MESSAGES` messages are loaded, and whole turns are dropped from the start until the history fits `CHAT_HISTORY_MAX_CHARS`. The kept history always starts with a user message, so tool results are never separated from their calls. The budget is in characters because not every provider SDK has a local tokenizer; this is an approximation (about 3 to 4 characters per token). The system prompt and the new message are always sent. Summarizing dropped turns is not done.
- **Model pinning:** a conversation stores its model only when the client explicitly chose a non-default one; otherwise it follows the provider's configured model, so changing configuration does not strand old conversations.

## Consequences
+ The same behavior on every provider. A conversation can continue on a different provider. Data stays in our database.
− More input tokens per turn than server-side state would use. Trimming (and summarizing later) is our job.
− Character-based trimming can under- or over-fill a model's context; set the budget well below the smallest context window in use.

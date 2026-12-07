# ADR-0003: The application executes tools; SDK auto-execution is off

- Status: Accepted (implemented in Phase 8)
- Date: 2026-12-05, updated 2026-12-07

## Context
A model returning a tool call does not run the tool. `google-genai` can run Python callables automatically (`automatic_function_calling`), which would bypass our validation, timeouts, approval and auditing.

## Decision
A provider-agnostic `ToolLoop` owns execution. Tools are registered with a Pydantic argument model, an async handler and a `sensitive` flag. Adapters receive only JSON-schema declarations. Vertex automatic function calling is explicitly disabled. Invalid arguments go back to the model as a tool error. The loop stops at `MAX_TOOL_ITERATIONS`. Sensitive tools need approval (enforced in the agent).

Implementation choices (Phase 8):
- **Errors the model can fix are results, not exceptions:** unknown tool, arguments that are not a JSON object or fail validation (with the exact field errors), a timeout, an expected failure (`ToolError`, e.g. unknown order) or an unexpected one (a generic message; details only in the server log). The model sees the error and can retry or explain.
- **The limit is an error:** if the model still asks for tools on its last allowed call (`TOOL_MAX_ITERATIONS`, default 5), the turn fails with 502 `tool_iteration_limit` and nothing is stored. A final "answer without tools" call is not attempted, because some providers reject tool history without tool declarations and `tool_choice: none` is not available on Bedrock.
- **Forced choice applies once:** `tool_choice: required` or a named tool applies to the first model call only; later calls use auto, otherwise the model could never answer.
- **Parallel calls** in one response run concurrently (at most 16; more get an error result), each with `TOOL_TIMEOUT_SECONDS`. Results are truncated to `TOOL_MAX_RESULT_CHARS`.
- **Schemas** are reduced to a portable subset (inlined `$ref`, optional fields without `anyOf: [.., null]`), because the providers support JSON Schema unevenly. Tools are declared non-strict; the application validates.
- **Chat** enables tools per request by name (`tools: [...]`). Sensitive tools cannot be selected in chat (400); they run only in the agent, where a human approves them. Arguments and results are never logged.

## Consequences
+ Validation, timeouts, logging and approval behave the same on all providers.
− We write the loop ourselves (small).
− A tool that already ran is not undone when the turn later fails (the turn is not stored). Only read-only tools are available in chat for this reason.

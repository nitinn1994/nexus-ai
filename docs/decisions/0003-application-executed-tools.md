# ADR-0003: The application executes tools; SDK auto-execution is off

- Status: Proposed
- Date: 2026-12-05

## Context
A model returning a tool call does not run the tool. `google-genai` can run Python callables automatically (`automatic_function_calling`), which would bypass our validation, timeouts, approval and auditing.

## Decision
A provider-agnostic `ToolLoop` owns execution. Tools are registered with a Pydantic argument model, an async handler and a `sensitive` flag. Adapters receive only JSON-schema declarations. Vertex automatic function calling is explicitly disabled. Invalid arguments go back to the model as a tool error. The loop stops at `MAX_TOOL_ITERATIONS`. Sensitive tools need approval (enforced in the agent).

## Consequences
+ Validation, timeouts, logging and approval behave the same on all providers.
− We write the loop ourselves (small).

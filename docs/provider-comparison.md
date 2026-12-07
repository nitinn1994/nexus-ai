# Provider Comparison

Status: **Planning baseline.** "SDK surface" means the parameter or method exists in the installed package (checked 2026-12-05). Actual model support varies, so each adapter phase confirms it against official docs and, where credentials exist, live tests.

| Capability | OpenAI | Amazon Bedrock | Google Vertex AI | Azure OpenAI |
|---|---|---|---|---|
| Text generation | `responses.create` | `converse` | `aio.models.generate_content` | `responses.create` |
| Streaming | `stream=True` | `converse_stream` | `generate_content_stream` | `stream=True` |
| Tool calling | Function tools | `toolConfig` (model-dependent) | `FunctionDeclaration` (auto-call disabled) | Function tools |
| Structured output | `responses.parse` / JSON schema | `outputConfig.textFormat.jsonSchema` (model-dependent) | `response_json_schema` | JSON schema |
| Image input | Yes (model-dependent) | Content blocks (model-dependent) | `Part` inline/URI | Model-dependent |
| Embeddings | `embeddings.create` | `invoke_model` (Titan / Cohere embed models) | `embed_content` | `embeddings.create` |
| Native RAG (optional) | File search (built-in tool) | Knowledge Bases (`bedrock-agent-runtime.retrieve_and_generate`) | Vertex RAG Engine | Azure AI Search (via Foundry connection) |
| Safety layer | Moderation | Guardrails (`guardrailConfig`, `apply_guardrail`) | Safety settings / Model Armor config | Content filters (resource-level) |
| Auth | API key | IAM (default credential chain) | ADC / service account | Entra ID (`DefaultAzureCredential`), key fallback |
| Async SDK | Native | No (thread bridge) | Native (`client.aio`) | Native |

Tool history differences (handled in the adapters, Phase 8):

- **Bedrock:** Converse rejects `toolUse`/`toolResult` blocks unless the request has a
  `toolConfig`. When a later turn declares no tools, the adapter sends the earlier tool exchange
  as text (`[Called tool ...]`, `[Tool ... result: ...]`).
- **Vertex AI:** function calls must be sent back with their thought signatures. They are stored
  in `ToolCallPart.provider_data` and replayed from the database.
- **OpenAI / Azure:** function call items are replayed as is.

Whether every provider accepts a tool exchange in the history of a request that declares no
tools is checked only by the opt-in live test `test_tool_loop_then_follow_up_without_tools`.

Capabilities in the app are resolved per **provider and model**: a provider baseline plus model overrides from config. A request that needs a missing capability returns HTTP 422 `capability_not_supported`.

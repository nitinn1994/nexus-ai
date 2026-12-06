# ADR-0006: Async strategy for boto3

- Status: Accepted (implemented in Phase 3)
- Date: 2026-12-05, updated 2026-12-06

## Decision
Use the official synchronous `boto3` client, called with `asyncio.to_thread`.

For `converse_stream`, the blocking EventStream is consumed **one event per `to_thread` call**
(`iterate_in_thread` in `app/providers/bedrock/provider.py`). The proposal was a long-lived
worker thread feeding an `asyncio.Queue`. The per-event hop was chosen at implementation time
because it needs no queue, no extra thread lifecycle and no cancellation handshake. When the
consumer stops early, the adapter closes the EventStream and at most one in-flight read is
abandoned. Each hop costs microseconds, which is negligible next to token latency.

botocore's own retries are disabled (`retries={"total_max_attempts": 1}`) so they do not stack
with the `tenacity` policy. `read_timeout` is set to `REQUEST_TIMEOUT_SECONDS`, because
`asyncio.timeout` cannot interrupt a thread that is already blocked on the network.

## Alternatives rejected
`aioboto3` / `aiobotocore`: an extra third-party dependency that lags botocore releases.

## Consequences
+ Official SDK only.
+ Tests use botocore's real serializer and parser through a `before-send` hook
  (`tests/fakes/bedrock_server.py`). `botocore.stub.Stubber` was not enough: it cannot stub
  event streams.
− Uses default thread-pool threads under load (`max_pool_connections=32` on the client).
− botocore resolves credentials when the client is created, at app startup. On a machine with no
  credentials, that includes a probe of the EC2 metadata endpoint, about 2 s per client.

# ADR-0006: Async strategy for boto3

- Status: Proposed
- Date: 2026-12-05

## Decision
Use the official synchronous `boto3` client, called with `asyncio.to_thread`. For `converse_stream`, a worker thread reads the EventStream and pushes events into an `asyncio.Queue` that the adapter consumes as an async iterator. Cancellation closes the stream. boto3's own retries are set to `standard` mode with a low attempt count so they don't stack with our `tenacity` policy.

## Alternatives rejected
`aioboto3` / `aiobotocore`: an extra third-party dependency that lags botocore releases.

## Consequences
+ Official SDK only. Testable with `botocore.stub.Stubber`.
− Uses threadpool threads under load. The pool size is configurable.

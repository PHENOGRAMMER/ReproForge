# ReproForge Workload Specification v1

Status: Initial engineering specification
Version: 1.0
Scope: Sequential workload replay and request-level minimisation

## 1. Purpose

A workload is a versioned, machine-readable description of an execution that
ReproForge can replay, evaluate and minimise.

The specification defines:

- What is executed.
- Which runtime configuration is used.
- What constitutes the target failure.
- How a replay is classified.
- Which parts of the workload may be reduced.

The initial implementation targets deterministic failures. Intermittent
failures and concurrent execution schedules are future extensions.

## 2. Design principles

1. Replays must preserve request ordering.
2. Every workload must declare an explicit failure oracle.
3. A different or unrelated error must not count as reproducing the target failure.
4. Inconclusive executions must never be treated as successful reductions.
5. Every minimisation result must be replayable.
6. Workload files must not execute arbitrary embedded Python code.
7. The original workload must remain unchanged during minimisation.

## 3. Workload structure

A v1 workload contains these top-level fields:

| Field | Required | Description |
|---|---|---|
| schema_version | Yes | Workload specification version |
| workload_id | Yes | Unique workload identifier |
| description | Yes | Human-readable description |
| target | Yes | Adapter and target configuration |
| execution | Yes | Replay settings |
| requests | Yes | Ordered list of requests |
| failure_oracle | Yes | Definition of the target failure |
| minimization | Yes | Permitted reduction operations |

## 4. Initial JSON example

{
  "schema_version": "1.0",
  "workload_id": "synthetic-buffer-failure-001",
  "description": "Synthetic inference failure used to validate workload minimisation",
  "target": {
    "adapter": "synthetic",
    "config": {}
  },
  "execution": {
    "seed": 42,
    "timeout_seconds": 15,
    "repeat_count": 1
  },
  "requests": [
    {
      "id": "request-001",
      "input": {
        "prompt": "Normal inference request"
      },
      "parameters": {}
    },
    {
      "id": "request-002",
      "input": {
        "prompt": "Synthetic failure trigger"
      },
      "parameters": {}
    },
    {
      "id": "request-003",
      "input": {
        "prompt": "Additional inference request"
      },
      "parameters": {}
    }
  ],
  "failure_oracle": {
    "kind": "exception_signature",
    "exception_type": "SyntheticInferenceError",
    "message_contains": "synthetic failure"
  },
  "minimization": {
    "enabled": true,
    "reduction_units": [
      "requests"
    ],
    "preserve_order": true
  }
}

## 5. Target and adapter

The target identifies the execution adapter.

The adapter is responsible for:

- Accepting a validated workload request.
- Executing the requested operation.
- Returning structured execution results.
- Reporting execution errors without silently changing their meaning.

The initial adapter will be named `synthetic`.

Future adapters may support:

- Hugging Face Transformers.
- vLLM.
- OpenAI-compatible inference endpoints.
- Other supported inference runtimes.

Adapter-specific configuration belongs inside `target.config`.

## 6. Execution settings

The execution object defines:

| Field | Type | Meaning |
|---|---|---|
| seed | Integer or null | Requested random seed |
| timeout_seconds | Positive number | Maximum duration of a replay |
| repeat_count | Positive integer | Number of baseline executions |

A seed is a requested execution condition. It does not guarantee deterministic
behaviour across different hardware, kernels or runtime implementations.

The execution record should capture the actual environment separately from
the workload definition.

## 7. Failure oracle

The failure oracle defines the specific behaviour that ReproForge must preserve.

Initial supported kind:

### exception_signature

Fields:

- kind: `exception_signature`
- exception_type: Expected exception class name.
- message_contains: Optional stable message fragment.

The oracle is declarative. It does not execute arbitrary user-supplied code.

### Replay outcomes

Every replay must produce exactly one of three classifications:

| Outcome | Meaning |
|---|---|
| FAIL | The declared target failure was observed |
| PASS | Execution completed without the target failure |
| INCONCLUSIVE | Execution could not establish either result reliably |

Examples of INCONCLUSIVE:

- An unrelated exception occurred.
- The adapter failed to initialise.
- The replay timed out.
- Required evidence was unavailable.
- The workload could not be executed as specified.

A minimisation candidate may only be accepted when the target failure is
confirmed. PASS and INCONCLUSIVE are never equivalent.

## 8. Initial minimisation scope

Version 1 supports request-level reduction.

A workload contains an ordered `requests` array. The minimiser may remove
requests while preserving their original relative order.

The following rules apply:

- Request identifiers must be unique within a workload.
- Remaining requests must retain their original order.
- The minimiser must not silently modify request contents.
- The original workload must be retained.
- Every candidate must be evaluated using the same failure oracle.
- Inconclusive candidates must not be accepted as passing reductions.

The initial implementation will investigate delta debugging and compare its
execution cost against a sequential deletion baseline.

Token-level prompt reduction, parameter minimisation, state minimisation and
concurrency-schedule reduction are not part of v1.

## 9. Execution evidence

Each replay should produce a structured record containing:

- Workload identifier.
- Candidate identifier.
- Execution start and end timestamps.
- Adapter identifier.
- Requested seed.
- Replay outcome.
- Observed exception type and message, when available.
- Execution duration.
- Retry or repetition number.
- Environment information.
- Failure-oracle evaluation details.

Evidence should be retained independently of temporary console output.

## 10. Invariants

The implementation must enforce these invariants:

1. Invalid workloads are rejected before execution.
2. The input workload is never mutated.
3. Candidate workloads have unique request identifiers.
4. Request ordering is stable.
5. Oracle classification is explicit.
6. Unrelated errors cannot be reported as target failures.
7. Every accepted reduction has supporting replay evidence.
8. The final minimized workload can be exported independently.

## 11. Future extensions

The following are intentionally deferred:

- Token and text-span minimisation.
- Nested JSON field reduction.
- Generation parameter reduction.
- Model and runtime configuration reduction.
- Intermittent failure probability estimation.
- Concurrent request interleaving and schedule minimisation.
- Activation and internal tensor evidence.
- Automated component-level diagnosis.
- Regression-test generation.
- Compute- and budget-aware minimisation.

These extensions must preserve backward compatibility or use a new
specification version where necessary.

## 12. Initial acceptance criteria

The first implementation of this specification is complete when:

- A valid synthetic workload can be loaded and validated.
- An invalid workload is rejected with a useful error.
- The synthetic adapter can execute ordered requests.
- The failure oracle can classify FAIL, PASS and INCONCLUSIVE.
- The original workload remains unchanged.
- A candidate with fewer requests can be replayed.
- A minimized workload can be exported and replayed independently.

---

ReproForge
Automated Failure Reproduction and Minimisation

## 13. Initial replay implementation note

The first in-process replay engine checks the configured deadline between
requests and after adapter calls return. It cannot forcibly interrupt an
adapter that blocks indefinitely inside a call.

Hard timeout enforcement requires process-isolated execution and is not
claimed by the initial in-process implementation.

Each repeat_count attempt uses a fresh adapter instance so that adapter
state does not leak between independent replay attempts.

# Contract-driven dependency and state ownership

## Dependency direction

```text
Plan source (standalone scheduler | vLLM observer | recorded replay)
    -> ExecutionPlan -> Session/Lifecycle -> Workload cursor -> Driver -> Backend
vLLM observer -> Coordinator -> Transport -> live C++ session
verification oracle -> recorded evidence <- production modules
```

`Backend` never depends on plan sources or vLLM. Workload generation never
depends on IPC, backend timing, RTL, or native scheduling. Verification reads
records and uses a separate reference calculation; it does not call the
production cursor to derive expected answers.

## State ownership

| State | Owner / writer | Readers | Lifetime / failure |
| --- | --- | --- | --- |
| Native scheduler, request status, native KV allocator | vLLM / vLLM only | observer | authoritative; never written by tiny-vLLM |
| PLAN/RESULT observation | Native observer / observer only | coordinator, transport | one native iteration; observation failure stops run |
| Protocol phase and subprocess | Transport / transport only | coordinator | SESSION through CLOSE; error terminal |
| Model/backend join admission | Coordinator / coordinator only | observer | one iteration; no PLAN before COMMITTED |
| External computed frontier, prompt boundary, mapping, active ownership, finished IDs | ExternalSession / session only | driver indirectly via validated plans | session; invalid transition terminal |
| Cursor phase, layer, pending dependencies | AccessCursor / cursor only | driver | one plan; discarded after drain |
| Transaction IDs, offered/in-flight set, outstanding counters | TransactionDriver / driver only | sink/backend | one execute call; timeout fails caller |
| Accepted work and completion queue | Backend / backend only | driver | backend lifetime; drain required |
| Standalone reservation/block ownership | PagedKVManager / standalone only | standalone scheduler | standalone run; released at finish |

The external C++ maps are deliberately validation shadow state, not a second
allocator. They may reject a contradictory authoritative observation but never
choose a block or schedule work.

## Ownership enforcement

`AccessCursor` owns its progress state. Its layer, pending, read/write, and
completion fields are private; only `next()`, `accepted()`, and `completed()`
may transition them. `TransactionDriver` can observe `layer()` and `done()` but
cannot rewrite cursor progress. This makes the table above an implementation
constraint rather than documentation alone.

`Stats` has deliberately shared, explicit writers: `TransactionDriver` writes
transaction and backend-progress counters, while standalone/session lifecycle
code writes request lifecycle counters. Backends own only their private
simulation state; sinks receive immutable event snapshots. It would be
incorrect to claim exclusive ownership of `Stats` by a single module.

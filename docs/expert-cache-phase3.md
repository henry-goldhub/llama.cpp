# Phase 3 proposal - exclusive expert storage on CUDA

**Status: design for review.** [Phase 2](expert-cache-phase2.md) plans moves on the CPU.
Phase 3 would execute those moves on one NVIDIA GPU and verify every byte before inference uses the storage.
This document adds no executable code.

## Scope

Start with Windows x64 and an RTX 5080 with 16 GiB VRAM and 32 GiB system RAM.
Use small deterministic synthetic weights so correctness tests can run without a model download.
Support fixed capacities, separate up, gate and down tensors, multiple size classes and one writer.
At each published generation, every routed (layer, expert) has exactly one authoritative home in VRAM or mapped RAM.

Defer the GGUF loader, fused gate/up and auxiliary tensors, SSD and lent slots, resizing, multi-GPU,
CUDA graph capture, profiling and inference kernels. No model-fit or throughput claim follows from this test.

## Allocation and addressing

Use [geometry](../ggml/src/ggml-cuda/expert-geometry.h) for per-class slice sizes and
[install_layout](../ggml/src/ggml-cuda/expert-location.h) for physical slot counts.
Allocate one device arena and one writable mapped, pinned host arena per nonempty class and tensor kind.
Use `cudaMalloc`, `cudaHostAllocMapped` with `cudaHostAlloc`, and `cudaHostGetDevicePointer`.
Keep CPU and GPU addresses distinct. Never write into a mapped GGUF file.

- Check device mapping support and validate geometry, counts, alignment and all size arithmetic before allocation.
- Round each kind's slice size up to a 256-byte pitch. A slot groups the same index in all three arenas of its class.
  Charge each tier the sum of physical slots times pitch for every class and kind, plus its owned metadata and staging.
  Device slot counts already include the spare. Exclude that slot from usable placement capacity.
- Enforce explicit device, host and pinned-memory limits. Report payload, padding, spares and metadata separately.
  Clean up partial allocations on failure. Never allocate a full host mirror or silently exceed a limit.
- Use a stable device table indexed by layer and expert. Each entry carries a tier and slot.
  Layer metadata supplies the class. Dense layers and missing expert IDs use an invalid entry.
  Resolve each tensor as its tier/class/kind base plus slot times pitch. A test kernel must read both tiers this way.
- Seed the initial assignment directly into its final slots, one slice at a time. Generate expected bytes from
  layer, expert, kind and offset so the test never needs a second copy of the model.

## Exchange protocol

Use [plan_install and verify_assignment](../ggml/src/ggml-cuda/expert-plan.h) with
`has_host_master=false`, `spare_slots=1`, `has_file=false`, equal exchanges and fixed layouts.
Reserve one rotating VRAM spare per class that exchanges experts. This follows the planner's existing move order.
An in-place swap kernel can be compared later if the spare cost matters.

For example, promote B from RAM slot 0 while evicting A from VRAM slot 0.

| Step | VRAM 0 | VRAM 1 | RAM 0 | Reader access |
| --- | --- | --- | --- | --- |
| Initial | A | spare | B | generation 0 |
| Copy B into spare | A | B | B | blocked |
| Copy A to B's old slot | spare | B | A | blocked |
| Publish new table | spare | B | A | generation 1 |

A spare may contain stale bytes. It has no live owner. Transient copies during exchange do not count as two published homes.

1. Reject stale generations and invalid transactions before any writes. Replay move ownership on CPU metadata,
   checking class, source owner, free destination, bounds and final assignment including spares.
2. Block new readers and wait for prior reader events. Use a single nonblocking copy stream.
   Enqueue each move's three `cudaMemcpyAsync` transfers in planner order. Do not reorder by direction.
3. Enqueue the new device table after all transfers. Record a completion event. Only after successful completion
   advance the CPU generation, release readers and allow reuse of staging buffers. Readers on another stream
   must observe the published generation before dereferencing the table.
4. A preflight rejection leaves the current generation usable. After the first write may have started,
   any copy, publication or synchronization failure invalidates the arena. Stop readers, drain outstanding work
   and require reinitialization from a trusted source. Keeping the old table alone cannot restore overwritten bytes.
   Do not release memory while pending work might still reference it.

## Acceptance criteria for the future implementation

All checks below are pending. Record the build, GPU, driver, CUDA version, seed and measured allocation totals with results.

- [ ] **Build isolation.** The five Phase 2 CPU tests still pass in Debug and Release with CUDA disabled.
      A CUDA-enabled build exposes a separate opt-in GPU test. A missing device reports a skip, never a GPU pass.
- [ ] **Budget enforcement.** Exact-fit budgets succeed. One byte below each required limit, arithmetic overflow,
      unsupported mapping and unsupported layouts fail with a reason. Include a test that charges the spare once.
- [ ] **Addressing.** A device kernel verifies every payload byte for two unequal size classes, odd slice sizes,
      dense gaps and absent IDs. Check padding canaries and confirm the device table agrees with the CPU assignment.
- [ ] **Repeated exchange.** Replay at least 1,000 seeded generations, including no change, one pair, full turnover
      and more pairs than spares. Verify every generation against an independent CPU oracle. Require zero mismatches,
      duplicate homes, lost experts or occupied spares. Compare transferred byte counts with the planner.
- [ ] **Ordering.** Delay an existing reader on a second stream while requesting an exchange. It must read only
      the old payload. The next reader must see only the new generation. Reject overlapping writers and stale plans.
- [ ] **Recovery.** Inject an invalid move, a partial allocation failure, a failure after promotion and a table
      publication failure. Verify preflight preserves the old generation, partial writes prevent reads, and a clean
      rebuild restores correct payloads. Repeat create/destroy cycles with zero outstanding owned allocations or events.
- [ ] **Evidence.** Run the GPU test under Compute Sanitizer memcheck with leak checks. Report errors, peak owned
      host/device bytes and exchange times separately from verification time. No tokens-per-second threshold applies.

Before Phase 4, inspect the intended GGUF for separate or fused projections and measure the unmodified inference baseline.
Large pinned allocations under Windows remain an open feasibility question even if these bounded tests pass.

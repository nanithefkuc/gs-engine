# `gs-engine` Unsafe Residue Ledger

Library code in `src/` enforces `#![forbid(unsafe_code)]` at the crate root
([`src/lib.rs`](src/lib.rs)) and owns zero `unsafe`: architecture-specific
field, transform, and metric kernels live upstream in `fgf`, `butterfly-fft`,
and `softmetric`, while polynomial and module algebra live in `poly-ring` and
`polymat`. Benchmark targets in `benches/` (`gs`, `kv`, `interpolation`, and
`batch`) also enforce `#![forbid(unsafe_code)]`.

The sole `unsafe` residue in the repository is the trait-mandated `GlobalAlloc`
surface of test-only allocators used to prove steady-state zero-allocation
guarantees (`A4`) and fallible-reservation (`ReserveFailed`) handling. Every
test allocator carries a per-item `#[allow(unsafe_code)]` with an adjacent
`SINCE–THUS` safety proof, forwards unchanged pointers and layouts to
`std::alloc::System`, uses thread-local gating so sibling tests are unaffected,
and never refuses while unwinding so assertion failures remain visible. Any new
`unsafe` requires a per-item `#[allow(unsafe_code)]`, a `SINCE–THUS` proof, and
an entry here.

| Where | Why unsafe remains |
| --- | --- |
| `tests/zero_alloc.rs`: `CountingAllocator` (`GlobalAlloc`) | Test-only allocation counter proving steady-state zero allocation for warmed `Decoder`, `Interpolator`, and workspace paths. Unchanged pointers and layouts forward to `std::alloc::System`; only the gated thread increments the counter; null allocations are not counted. |
| `tests/alloc_failures.rs`: `FailingAllocator` (`GlobalAlloc`) | Test-only refusal gate for `try_reserve*` failure recovery and transactional output preservation. Refuses only when the thread-local gate triggers and never while unwinding; otherwise forwards unchanged to `std::alloc::System`. |

`MIRI` is empty (`MIRI=""` in `scripts/common.sh`): the library owns no `unsafe`,
so `just validate miri` reports and skips.

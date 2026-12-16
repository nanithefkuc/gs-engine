# Benchmarks

## How to Read These Results
- Host order: `Intel Core i7-12700K (Golden Cove) / Intel Core i5-1135G7 (Willow Cove)` (`-` means not measured).
- Direction: lower latency (`ns/op` and `ns/batch`) is better.
- Geometry & byte accounting: `RS(n, k)` over field `F` encodes `k` message symbols
  into `n` evaluation points of `F`. Hard-decision GS runs `gs::Decoder::decode_into`
  at target Hamming radius `tau`; soft-decision KV runs `kv::Decoder` (`assign_into`,
  `assign_sparse_into`, `decode_into`, `decode_sparse_into`) at constraint budget `C`;
  batch measurements cover `16`-frame and `64`-frame batches (`decode_batch_into` vs
  `decode_batch_par_into`). Decoder preparation, workspace allocation, and one
  recovery warmup run outside the timed region.
- Reproduction: 3-round medians via `just bench save <target>` / `just bench compare <target>`
  under `etale-bench` pinned to `ETALE_CORE` (`gs`, `kv`, `batch`; `--warm-up-time 1 --measurement-time 2 --sample-size 30`).

## Hosts & Provenance

| Host | Microarchitecture | Native Tier | OS | Rust | Revision |
| --- | --- | --- | --- | --- | --- |
| Intel Core i7-12700K | Golden Cove | v3_gfni_crypto | Linux 7.2.6 x86_64 | rustc 1.100.1 | 0.2.0 |
| Intel Core i5-1135G7 | Willow Cove | v4x | Linux 7.2.7 x86_64 | rustc 1.100.1 | 0.2.0 |

## Guruswami–Sudan Hard-Decision Decoding (Native Best Tier)

| Field | Code | Radius | `gs::Decoder::decode_into` (ns/op) |
| --- | --- | ---: | ---: |
| `GF(2^16)` | `RS(15, 5)` | 6 | 32972 / - |
| `GF(2^8)` | `RS(63, 31)` | 17 | 81504 / - |
| `GF(2^8)` | `RS(255, 223)` | 16 | 105400 / - |
| `Goldilocks` NTT | `RS(64, 32)` | 17 | 1808800 / - |
| `Goldilocks` NTT | `RS(128, 96)` | 16 | 335030 / - |
| `Mersenne31` | `RS(32, 16)` | 9 | 325540 / - |

## Kötter–Vardy Soft-Decision Decoding (Native Best Tier)

| Field | Code | Input | Budget | Assign (ns/op) | Decode (ns/op) |
| --- | --- | --- | ---: | ---: | ---: |
| `GF(2^4)` | `RS(15, 7)` | Dense `QaryView` | 60 | 7498 / - | 43326 / - |
| `GF(2^4)` | `RS(15, 7)` | Sparse `SparseView` | 60 | - / - | 38342 / - |
| `GF(2^8)` | `RS(15, 7)` | Dense `QaryView` | 60 | 94674 / - | 108570 / - |
| `GF(2^8)` | `RS(15, 7)` | Sparse `SparseView` | 60 | - / - | 13833 / - |
| `GF(2^8)` | `RS(63, 31)` | Dense `QaryView` | 250 | 402290 / - | 484240 / - |
| `GF(2^8)` | `RS(63, 31)` | Sparse `SparseView` | 250 | - / - | 64860 / - |
| `GF(2^8)` | `RS(255, 223)` | Dense `QaryView` | 512 | 1509200 / - | 1715700 / - |
| `GF(2^8)` | `RS(255, 223)` | Sparse `SparseView` | 512 | - / - | 169150 / - |
| `Goldilocks` NTT | `RS(64, 32)` | Sparse `SparseView` | 250 | 11739 / - | 540310 / - |

## Batch Decoding (Native Best Tier)

| Decoder | Code | Batch Size | Sequential (ns/batch) | Parallel (ns/batch) |
| --- | --- | ---: | ---: | ---: |
| `gs::Decoder` (`GF(2^16)`) | `RS(64, 16)` | 16 | 301900 / - | 301220 / - |
| `gs::Decoder` (`GF(2^16)`) | `RS(64, 16)` | 64 | 1215400 / - | 1206600 / - |
| `gs::Decoder` (`GF(2^8)`) | `RS(63, 31)` | 16 | 1356800 / - | 1378700 / - |
| `gs::Decoder` (`GF(2^8)`) | `RS(63, 31)` | 64 | 5365300 / - | 5369400 / - |
| `kv::Decoder` (`GF(2^8)`) | `RS(63, 31)` | 16 | 7650000 / - | 7660600 / - |
| `kv::Decoder` (`GF(2^8)`) | `RS(63, 31)` | 64 | 30694000 / - | 30713000 / - |

## Competitor Matrix

No direct non-copyleft Rust competitor found covering generic-field
Guruswami–Sudan or Kötter–Vardy algebraic list decoding (`reed-solomon-erasure`,
`reed-solomon-simd`, and similar crates cover erasure or bounded-distance
decoding only; copyleft algebraic list decoders such as Percy++ and DECODING
are GPL and excluded from the build).

## Unstable Cells

*(None; all 33 measured `Intel Core i7-12700K` cells exhibited `<= 2.92%` 3-round spread. `Intel Core i5-1135G7` benchmark measurements are deferred (`-`).)*

## Caveats & Measurement Details

- Every benchmark target constructs domains, decoders, and inputs, warms
  caller-owned `Workspace` / `CandidateList` / `MultiplicityMatrix` buffers,
  and checks planted message recovery before entering Criterion's timed loop.
- Measurements run exclusively under `etale-bench` (`setarch -R`) pinned to a
  single core via `taskset -c "$ETALE_CORE"` (which restricts `batch`
  parallel `decode_batch_par_into` rows to single-core scheduling alongside
  sequential rows), with interleaved baseline/candidate comparison within one
  session.
- Native per-field dispatch selects `v3_gfni_crypto` for `GF(2^8)` and
  `GF(2^16)`, `v3` for `Mersenne31` and `Goldilocks`, and `scalar` for
  `GF(2^4)` on `Intel Core i7-12700K`.
- Deterministic common-random-number waterfall simulation parity is verified in
  `tests/waterfall.rs` using `wchannel 0.2.0` (`dev-dependency`).
- `Intel Core i5-1135G7` (`v4x`) benchmark measurements are deferred (`-`) in
  this revision due to concurrent shared-lock occupancy on that compute host;
  release validation suites run on it separately.
- Unstable calibration benchmarks behind `internals` (`benches/interpolation.rs`)
  are excluded and never published here.

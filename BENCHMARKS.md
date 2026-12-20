# Benchmarks

## How to Read These Results
- Host order: `Intel Core i7-12700K (Golden Cove) / Intel Core i5-1135G7 (Willow Cove)` (`-` means not measured or unsupported).
- Direction: lower latency (`ns/op` and `ns/batch`) is better.
- Geometry & byte accounting: `RS(n, k)` over field `F` encodes `k` message symbols
  into `n` evaluation points of `F`. Hard-decision GS runs `gs::Decoder::decode_into`
  at target Hamming radius `tau`; soft-decision KV runs `kv::Decoder` (`assign_into`,
  `assign_sparse_into`, `decode_into`, `decode_sparse_into`) at constraint budget `C`;
  batch measurements cover `16`-frame and `64`-frame batches (`decode_batch_into` vs
  `decode_batch_par_into`). Decoder preparation, workspace allocation, and one
  recovery warmup run outside the timed region.
- Reproduction: 3-round medians via `just bench save <target>` / `just bench compare <target>`
  under `etale-bench` pinned to `ETALE_CORE` (`gs`, `kv`, `batch`, `curve`; `--warm-up-time 1 --measurement-time 2 --sample-size 30`).

## Hosts & Provenance

| Host | Microarchitecture | Native Tier | OS | Rust | Revision |
| --- | --- | --- | --- | --- | --- |
| Intel Core i7-12700K | Golden Cove | v3_gfni_crypto | Linux 7.2.6 x86_64 | rustc 1.100.1 | 0.2.0 |
| Intel Core i5-1135G7 | Willow Cove | v4x | Linux 7.2.7 x86_64 | rustc 1.100.1 | 0.2.0 |

## Guruswami–Sudan Hard-Decision Decoding (Native Best Tier)

| Field | Code | Radius | `gs::Decoder::decode_into` (ns/op) |
| --- | --- | ---: | ---: |
| `GF(2^16)` | `RS(15, 5)` | 6 | 32717 / 64654 |
| `GF(2^8)` | `RS(63, 31)` | 17 | 81975 / 171630 |
| `GF(2^8)` | `RS(255, 223)` | 16 | 104250 / 211230 |
| `Goldilocks` NTT | `RS(64, 32)` | 17 | 1809500 / 2993900 |
| `Goldilocks` NTT | `RS(128, 96)` | 16 | 334400 / 643550 |
| `Mersenne31` | `RS(32, 16)` | 9 | 325080 / 640990 |

## Kötter–Vardy Soft-Decision Decoding (Native Best Tier)

| Field | Code | Input | Budget | Assign (ns/op) | Decode (ns/op) |
| --- | --- | --- | ---: | ---: | ---: |
| `GF(2^4)` | `RS(15, 7)` | Dense `QaryView` | 60 | 7498 / 15914 | 43326 / 92222 |
| `GF(2^4)` | `RS(15, 7)` | Sparse `SparseView` | 60 | - / - | 38342 / 81678 |
| `GF(2^8)` | `RS(15, 7)` | Dense `QaryView` | 60 | 94674 / 199050 | 108570 / 225090 |
| `GF(2^8)` | `RS(15, 7)` | Sparse `SparseView` | 60 | - / - | 13833 / 25587 |
| `GF(2^8)` | `RS(63, 31)` | Dense `QaryView` | 250 | 402290 / 836710 | 484240 / 1016100 |
| `GF(2^8)` | `RS(63, 31)` | Sparse `SparseView` | 250 | - / - | 64860 / 147750 |
| `GF(2^8)` | `RS(255, 223)` | Dense `QaryView` | 512 | 1509200 / 3096200 | 1715700 / 3470000 |
| `GF(2^8)` | `RS(255, 223)` | Sparse `SparseView` | 512 | - / - | 169150 / 324970 |
| `Goldilocks` NTT | `RS(64, 32)` | Sparse `SparseView` | 250 | 11739 / 25606 | 540310 / 1014500 |

## Batch Decoding (Native Best Tier)

| Decoder | Code | Batch Size | Sequential (ns/batch) | Parallel (ns/batch) |
| --- | --- | ---: | ---: | ---: |
| `gs::Decoder` (`GF(2^16)`) | `RS(64, 16)` | 16 | 301900 / 641840 | 301220 / 654860 |
| `gs::Decoder` (`GF(2^16)`) | `RS(64, 16)` | 64 | 1215400 / 2563900 | 1206600 / 2578500 |
| `gs::Decoder` (`GF(2^8)`) | `RS(63, 31)` | 16 | 1356800 / 2921000 | 1378700 / 2944500 |
| `gs::Decoder` (`GF(2^8)`) | `RS(63, 31)` | 64 | 5365300 / 11281000 | 5369400 / 11324000 |
| `kv::Decoder` (`GF(2^8)`) | `RS(63, 31)` | 16 | 7650000 / 16484000 | 7660600 / 16494000 |
| `kv::Decoder` (`GF(2^8)`) | `RS(63, 31)` | 64 | 30694000 / 63989000 | 30713000 / 64107000 |

## Algebraic-Geometry Curve List Decoding (`curve` Feature, Native Best Tier)

Warmed `curve::Workspace` and `curve::CandidateList` (zero steady-state heap
allocations across all measured geometries below; 3-round medians, `<= 0.8%`
3-round spread across every cell on both hosts):

| Curve & Field | Operation | Code & Parameters | Latency (ns/op) |
| --- | --- | --- | ---: |
| Hermitian `GF(4)` ($g=1$) | `curve::GsDecoder` (`new_binary`) | $n=8, \deg G=3, \tau=2$ | 33088 / 68020 |
| Hermitian `GF(9)` ($g=3$) | `curve::GsDecoder` (`new`) | $n=27, \deg G=8, \tau=11$ | 163650000 / 387380000 |
| Klein quartic `GF(8)` ($g=3$) | `curve::GsDecoder` (`new_binary`) | $\deg G=6, \tau=8$ | 298030 / 601820 |
| Hermitian `GF(9)` ($g=3$) | `curve::KvDecoder` (`new`) | $n=27, \deg G=8$, `Budget::Cost(45)` | 316920 / 704460 |
| Hermitian `GF(9)` ($g=3$) | `curve::Interpolator` (`new`) | $n=27, \deg G=8, m=1$ | 50556 / 120300 |

## Competitor Matrix

Non-copyleft libraries were prioritized first: no direct non-copyleft Rust, C,
or C++ library was found covering generic-field Guruswami–Sudan or
Kötter–Vardy algebraic list decoding (`reed-solomon-erasure`,
`reed-solomon-simd`, `schifra`, and `aff3ct` provide erasure or bounded-distance
decoding only; `lambdaworks` under `Apache-2.0` ships only a BabyBear
hint-assisted example that passes received values into root finding). Because no
direct non-copyleft competitor exists, out-of-tree measurements for
`DECODING 0.4` (`GPL-2.0-or-later`, C + GMP) and `Percy++` (`b0cbb083`,
`GPL-2.0-only`, Cohn–Heninger lattice route, C++ + NTL 11.5.1 + GMP) are
included here in `BENCHMARKS.md` only, interleaved in one session per host with
`gs-engine` on identical problem vectors. Zero copyleft source code, APIs,
calling conventions, or binaries exist anywhere in this repository.

| Field | Code | Radius | `gs-engine` (ns/op) | `DECODING 0.4` (ns/op) | `Percy++` (ns/op) |
| --- | --- | ---: | ---: | ---: | ---: |
| `GF(2^16)` | `RS(15, 5)` | 6 | 32717 / 64654 | 726094 / 1522545 | 764056 / 1283803 |
| `GF(2^8)` | `RS(63, 31)` | 17 | 81975 / 171630 | 133569920 / 262048532 | 22432203 / 39624820 |
| `GF(2^8)` | `RS(255, 223)` | 16 | 104250 / 211230 | 2684758 / 5572793 [^dec_sudan] | 2922917836 / 5284571410 |
| `Goldilocks` NTT | `RS(64, 32)` | 17 | 1809500 / 2993900 | - / - [^dec_prime] | 63721073 / 106916208 |
| `Goldilocks` NTT | `RS(128, 96)` | 16 | 334400 / 643550 | - / - [^dec_prime] | 100027835 / 176879224 |
| `Mersenne31` | `RS(32, 16)` | 9 | 325080 / 640990 | - / - [^dec_prime] | 22609120 / 38877526 |

[^dec_sudan]: DECODING 0.4 multiplicity-1 Sudan path; general-multiplicity Guruswami–Sudan exceeds available memory on this code.
[^dec_prime]: Unmodified DECODING 0.4 fails on 31-bit and 64-bit prime fields.

## Unstable Cells

Cells with `> 5.0%` 3-round `(max - min) / median` spread across all measured
sessions:

| Host | Benchmark | Cell | 3-Round Spread |
| --- | --- | --- | ---: |
| Intel Core i5-1135G7 | `gs-engine` `kv` | `GF(2^8) RS(15, 7)` dense `assign_into` | 6.64% |
| Intel Core i5-1135G7 | `gs-engine` `kv` | `GF(2^8) RS(15, 7)` dense `decode_into` | 6.03% |
| Intel Core i5-1135G7 | `Percy++` | `Mersenne31 RS(32, 16)` (`tau=9`) | 5.91% |

All remaining cells exhibited `<= 3.69%` spread on `Intel Core i7-12700K` and
`<= 4.93%` spread on `Intel Core i5-1135G7` (`<= 2.75%` across all other
`gs-engine` cells on `Intel Core i5-1135G7`).

## Caveats & Measurement Details

- Every benchmark target constructs domains, decoders, and inputs, warms
  caller-owned `Workspace` / `CandidateList` / `MultiplicityMatrix` buffers,
  and checks planted message recovery before entering Criterion's timed loop.
- Measurements run exclusively under `etale-bench` (`setarch -R`) pinned to a
  single core via `taskset -c "$ETALE_CORE"` (which restricts `batch`
  parallel `decode_batch_par_into` rows to single-core scheduling alongside
  sequential rows), with interleaved 3-round execution within one session per
  host.
- Native per-field dispatch selects `v3_gfni_crypto` (`Intel Core i7-12700K`) or
  `v4x` (`Intel Core i5-1135G7`) for `GF(2^8)` and `GF(2^16)`, `v3` (`Intel Core
  i7-12700K`) or `v4x` (`Intel Core i5-1135G7`) for `Mersenne31` and
  `Goldilocks`, and `scalar` for `GF(2^4)` on both hosts.
- Deterministic common-random-number waterfall simulation parity is verified in
  `tests/waterfall.rs` using `wchannel 0.2.0` (`dev-dependency`).
- Out-of-tree competitor binaries (`DECODING 0.4` and `Percy++`) were built
  natively outside the workspace, fed identical evaluation-point and
  received-word inputs per geometry, verified for planted message recovery
  during warmup, and timed with `GF(2^16)` field-isomorphism setup outside the
  measured region (30 samples per round on sub-200 ms calls, 5 samples per
  round on longer calls).
- Unstable calibration benchmarks behind `internals` (`benches/interpolation.rs`)
  remain excluded and never published here.

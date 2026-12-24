# AGENTS.md — `gs-engine`

Crate-local operating guide for `gs-engine` (shared ecosystem rules live in
root `AGENTS.md`, `RULES.md`, and `CONTRIBUTING.md`).

- **Unsafe residue ledger:** `UNSAFE.md`
- **Public measurements:** `BENCHMARKS.md`; git-ignored `bench-records/` holds captures
- **Tooling scripts & constants:** `scripts/common.sh` (`scripts/{api,bench,checks,coverage}.sh`)

## Scope & Tooling Quick Start

`gs-engine` implements generic-field algebraic list decoding over any
`fgf::FieldBuffer` finite field: genus-zero Guruswami–Sudan (`gs`)
hard-decision decoding, Kötter–Vardy (`kv`) soft-decision decoding, general
nonuniform bivariate interpolation (`interpolation`), and optional
algebraic-geometry curve decoding (`curve`) over arbitrary multipoint
evaluation codes `C_L(D, G)`. Field arithmetic comes from `fgf`, structured
transforms from `butterfly-fft`, polynomial/root lifting from `poly-ring`,
module reduction from `polymat`, likelihoods from `softmetric`, and
function-field / dense linear algebra (behind `curve`) from `funcfield` and
`gfm`. Never re-host lower-crate algebra or write `unsafe` SIMD
(`#![forbid(unsafe_code)]`).

Run all build, test, and benchmark commands on a remote compute node (`U1`):

- `just doctor` — verify required tools and MSRV (`1.93`, edition 2024).
- `just test [ARGS]` / `just test tiers` / `just test tiers-strict` — host
  tests, `TIERS` sweep, or fail-closed strict sweep (`GS_ENGINE_REQUIRE_TIER`).
- `just validate` / `just validate <check>` — full PR gate or single check
  (`lint`, `doc`, `doc-stable`, `deps`, `features`, `miri`, `coverage`,
  `coverage-html`, `api`, `msrv`, `cross`, `package`, `publish-dry`, `release`).
- `just api-update` — regenerate committed `api/` inventory (authorized API changes only).
- `just bench <mode> [ARGS]` — Criterion targets `gs`, `kv`, `interpolation`,
  `batch`, `curve`, `linear` (pin to `ETALE_CORE` under `etale-bench` per `B2`).

## Closed Public Module Surface (`A1`, `A2`)

Every stable item has one canonical path; root re-exports and globs outside
`internals` are forbidden.

| Module | Public surface |
| --- | --- |
| `error` | `Error` (`#[non_exhaustive]`, 16 variants) |
| `params` | `Limits`, `GsParams`, `HermiteParams`, `InterpolationBounds`, `Resources`; (`linear`): `LinearLimits`, `LinearParams` |
| `list` | `CandidateList`, `Candidate`, `Metrics`, `ExactScore`; (`linear`): `AffineSubspace`, `AffineSubspaceIter`, `EnumerationStatus` |
| `interpolation` | `Interpolator`, `Workspace`, `Report`, `MultiplicityMatrix`, `MatrixView`, `Multiplicity`; (`linear`): `LinearInterpolator`, `LinearWorkspace`, `LinearInterpolant`, `LinearReport` |
| `gs` | `Decoder`, `Workspace`, `Report`, `Selection`, `CandidateOrder`, `HermiteDecoder`, `HermiteWorkspace`, `HermiteReport`; (`linear`): `DilationDecoder`, `DifferentialDecoder`, `LinearReport` |
| `kv` | `Decoder`, `Config`, `Workspace`, `Report`, `AssignmentReport`, `Assignment`, `Budget`, `UniformRowPolicy`, `SparseView`, `SparseSymbol`, `Omitted` |
| `curve` | Feature-gated (`curve`): `Geometry`, `Bounds`, `HardParams`, `Interpolator`, `Interpolant`, `GsDecoder`, `KvDecoder`, `Workspace`, `CandidateList`, `Candidate`, `InterpolationReport`, `DecodeReport` |
| `internals` | Feature-gated (`internals`) unstable facade (`K5`): `InterpolationRoute`, cost keys/selectors, Hasse verifiers, route-forcing helpers |

Private implementation modules: `batch`, `cost`, `domain`, `evaluate`,
`geometry`, `roots`. `src/lib.rs` and public facades declare submodules and
re-exports only. No backend names, tier lists, or crossover constants appear in
stable APIs (`A2`).

## Error Classification (`A3`)

Every fallible API returns `error::Error`:

| Variant | Condition |
| --- | --- |
| `GeometryOverflow { resource }` | Byte count, index, monomial count, or layout overflows `usize` |
| `ReserveFailed { bytes }` | Fallible heap reservation (`try_reserve*`) failed |
| `ResourceLimit { resource, required, limit }` | Demand exceeds caller-configured `Limits` ceiling |
| `NoFeasibleParameters { active, dimension, radius }` | No `(s, l, D)` satisfies Johnson/space/agreement bounds |
| `InsufficientSupport { active, dimension }` | Non-erased active coordinates `< dimension` |
| `InsufficientInterpolationSpace { monomials, constraints }` | Monomial count `A(D, l) <= constraints` |
| `InsufficientAgreement { weighted_degree, agreement_score }` | `D >= s * (active - radius)` |
| `DuplicateSymbol { coordinate }` | Duplicate symbol in `MatrixView` or `SparseView` row |
| `InvalidReliability { coordinate }` | `NaN`, `+inf`, `> 0.0`, or unnormalized (`max != 0.0`) row |
| `ImpossibleRow { coordinate }` | Every symbol at `coordinate` has `-inf` log-likelihood |
| `UnsatisfiedAssignmentBudget { requested, assigned }` | Requested KV budget could not be realized |
| `NoInformation` | All rows uninformative (`sum == 0` / uniform erased) in KV |
| `InvalidCurveGeometry { reason }` | Invalid AG curve support, divisor intersection, `k == 0`, or non-injective evaluation |
| `CurveComputationFailed { reason }` | Non-geometry upstream algebraic function-field failure |
| `SmallCharacteristic { characteristic, dimension, order }` | Field characteristic `< dimension` for certified differential order `>= 2` |
| `InvalidOrder { reason }` | Invalid dilation generator, anchor orbit, folding factor, or order |

Contract violations (`E3` — mismatched slice/domain lengths, `n == 0`, `k == 0`,
`k > n`, zero NTT shift, non-monotone/unsorted/zero-mult CSR `MatrixView`,
out-of-bounds/duplicate erasures, `retained_symbols == 0`, `Config` `dimension == 0`,
mismatched batch slice lengths) panic naming the operation before mutating
caller output.

## Feature Matrix

`Cargo.toml` dependencies use SemVer caret floors (`fgf`, `butterfly-fft`,
`poly-ring`, `polymat`, `softmetric`; optional `rayon`, `gfm`, `funcfield`;
dev-only `wchannel` tag, `gfm`, `criterion`) per `U4`.

| Feature | Effect |
| --- | --- |
| `default` | Enables `std` and `simd` |
| `std` | Forwards `*/std` to dependencies (weakly for `funcfield?`/`gfm?`); without defaults, `#![no_std]` + `alloc` |
| `simd` | Implies `std`; forwards `*/simd` to dependencies |
| `simd512` | Implies `simd`; forwards `*/simd512` to dependencies |
| `parallel` | Implies `std`; enables `rayon` and `decode_batch_par_into` on genus-0 and curve decoders |
| `curve` | Enables `funcfield` and `gfm`, exposing `pub mod curve` for multipoint AG list decoding |
| `linear` | Enables `gfm` (independent of `curve`) for Guruswami–Wang Folded-RS and Multiplicity linear-algebraic decoding |
| `internals` | Exposes `pub mod internals` (`K5`); activates no dependencies; no stability promise |

## Domain Invariants & Quality Gates

- **Characteristic-exact algebra:** General paths use `poly_ring::poly::binomial`
  and field negation via `fgf`; binary AFFT and Alekhnovich lifting are explicit
  `BinaryField` opt-ins (`new_binary`), NTT cosets use `new_ntt`, and `inv(0) == 0`
  from `fgf` is always guarded by explicit `is_zero()` checks.
- **Bounded & reusable resources (`A4`):** `Limits` / `LinearLimits` bound
  allocations and search; warmed `gs::Decoder`, `kv::Decoder`, and
  `interpolation::Interpolator` execute steady-state calls with zero heap
  allocations (`tests/zero_alloc.rs`). `poly_ring::eval::HermitePlan`-backed
  `HermiteDecoder`, `LinearInterpolator::new_multiplicity`, and
  `DifferentialDecoder` allocate during setup and jet reconstruction.
- **Transactional output & deterministic order:** Errors leave caller-owned
  `CandidateList`, `BivariatePolynomial`, and `MultiplicityMatrix` unchanged.
  Candidates are degree-`< k` message polynomials in canonical/ranked order
  (`CandidateOrder`, `ExactScore` -> `multiplicity_score` -> `distance`).
- **Tiers, coverage & unsafe:** `TIERS="v3_gfni_crypto v3 v2 scalar"` on x86
  (else `scalar`), `COV_MIN=95`, `COV_EMULATED_TIERS="v3_gfni_crypto"` under
  Intel SDE, `MIRI=""` (`UNSAFE.md`). Keep timings out of prose/commits (`B5`)
  and host aliases out of repos (`U2`).

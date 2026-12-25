# Changelog

All notable changes to gs-engine are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and
releases follow [Semantic Versioning](https://semver.org/).

## Unreleased

## [0.2.3] - 2026-12-25

### Changed

- Switched shifted weak-Popov interpolation row extraction in
  `interpolation::{module,reencode}` to `polymat 1.2.0` single-row extraction
  and curve interpolation in `curve::{filtration,workspace}` to `gfm 2.4.0`
  original-column kernel extraction and direct closure-based rectangular
  refill, avoiding full reduced-basis materialization, redundant
  refactorization, and secondary staging matrices
  ([#26](https://github.com/nanithefkuc/gs-engine/issues/26)).
- Raised `polymat` caret floor to `1.2.0` and `gfm` caret floor (optional
  `curve`/`linear` dependency and dev-dependency) to `2.4.0`.

## [0.2.2] - 2026-12-24

### Added

- Always-available multiplicity-weighted Hermite Guruswami–Sudan decoding in
  every characteristic via `params::HermiteParams` and `gs::{HermiteDecoder,
  HermiteWorkspace, HermiteReport}` (`Q in <M, Y - R>^w` using
  `poly_ring::eval::HermitePlan`, `polymat` shifted weak-Popov reduction, and
  existing root extraction with block erasure support). Uses exact integer
  Johnson feasibility inequalities (`K4`). Because `HermitePlan` allocates
  internally, Hermite setup and jet reconstruction are explicitly outside the
  steady-state zero-allocation guarantee (`A4`).
- Opt-in `linear` feature (`dep:gfm`, independent of `curve`, `#![no_std]` +
  `alloc` compatible) exposing unified Guruswami–Wang linear-algebraic list
  decoding:
  - `params::{LinearParams, LinearLimits}` (uniform Folded-RS shifts and
    sharper Hasse shifts for Univariate Multiplicity codes).
  - `list::{AffineSubspace, AffineSubspaceIter, EnumerationStatus}` with exact
    checked cardinality and deterministic bounded enumeration.
  - `interpolation::{LinearInterpolator, LinearWorkspace, LinearInterpolant,
    LinearReport}` reusing `polymat::PolynomialMatrix::reduce_weak_popov_scratch`
    and retaining every admissible reduced basis row.
  - `gs::{DilationDecoder, DifferentialDecoder, LinearReport}` intersecting
    full linear systems (including singular pivots, coupled constraints, `X^v`
    divisibility checks, degenerate rows, and trailing degrees `>= k`) via
    `gfm::dense::Ple`. `DifferentialDecoder::new_certified` enforces
    `char(F) >= k` (for `s >= 2`) and `1 <= s <= min(m, k)`, while
    `new_best_effort` operates in every characteristic and reports exact
    subspace dimensions and honest `EnumerationStatus` values.
  - Criterion benchmark target `benches/linear.rs` (`required-features =
    ["linear"]`).
- Feature-invariant `Error::SmallCharacteristic` and `Error::InvalidOrder`
  variants on `error::Error`.

### Changed

- Added `linear` to `API_STABLE_FEATURES`, expanded the `ECOSYSTEM` allowlist
  in `scripts/common.sh`, and extended `justfile` `lint`, `features`, and
  `cross` recipes to check `--no-default-features --features linear`,
  `--features linear`, and `--features curve,linear`.

## [0.2.1] - 2026-12-21

### Added

- Optional `curve` feature exposing `gs_engine::curve` (`Geometry`, `Bounds`,
  `HardParams`, `Interpolator`, `Interpolant`, `GsDecoder`, `KvDecoder`,
  `Workspace`, `CandidateList`, `Candidate`, `InterpolationReport`,
  `DecodeReport`) for multipoint algebraic-geometry Guruswami–Sudan hard list
  decoding, Kötter–Vardy soft list decoding, and nonuniform multiplicity
  interpolation across `RationalField`, `SimpleExtension`, and `RecursiveTower`
  presentations in `#![no_std]` + `alloc`.
- Feature-invariant `Error::InvalidCurveGeometry` and
  `Error::CurveComputationFailed` error variants, Criterion `curve` benchmark
  target, and curve zero-allocation, brute-force, falsifier, and `wchannel`
  test suites.

### Changed

- Replaced dense `Ple::rref_into` in curve Hasse interpolation with
  column-truncated active-submatrix `gfm::dense::Ple::redecompose_rect` plus
  single-column `Ple::right_kernel_column_into` back-solving, hoisted
  `binomial` coefficients and per-row `Y`-power weights out of inner column
  loops, and shrunk curve solver workspace sizing to match
  ([#17](https://github.com/nanithefkuc/gs-engine/issues/17)).
- Replaced eager full-table seeding in dense greedy KV multiplicity assignment
  (`kv::Decoder` and `curve::KvDecoder`) with a size-`n` lazy per-row frontier
  heap that expands row symbols on demand while preserving exact tie-breaking
  and budget semantics
  ([#18](https://github.com/nanithefkuc/gs-engine/issues/18)).
- Routed `gs::Decoder::decode_erasures_into` to uniform `Module` and
  `UniformReencode` solvers when eligible using reusable active-support scratch
  stored inside `UniformReencodeScratch`, preserving steady-state zero heap
  allocation and the committed public API surface (reusing
  `AlekhnovichScratch` past the root-extraction crossover is deferred to
  [#19](https://github.com/nanithefkuc/gs-engine/issues/19) pending
  [poly-ring#44](https://github.com/nanithefkuc/poly-ring/issues/44))
  ([#18](https://github.com/nanithefkuc/gs-engine/issues/18)).
- Switched optional `funcfield` from git tag `v0.1.0` to published crates.io
  caret floor `0.1.1`, raised `gfm` caret floor to `2.3.0` (for
  `Ple::redecompose_rect` and `Ple::right_kernel_column_into`), and refreshed
  `Cargo.lock` across ecosystem crates (`butterfly-fft 2.1.0`, `fgf 4.5.1`,
  `funcfield 0.1.1`, `order-domain 0.1.1`, `gfm 2.3.0`, `poly-ring 2.5.0`,
  `polymat 1.1.2`, `softmetric 0.1.1`).
- Ignored Python bytecode (`__pycache__/`, `*.pyc`) in `.gitignore` and set
  `PYTHONDONTWRITEBYTECODE: "1"` in the publish workflow so API surface checks
  do not dirty release checkouts.
- Raised SemVer caret floors to `poly-ring = "2.4.0"`, `polymat = "1.1.1"`, and
  `gfm = "2.2.4"` (optional under `curve` and dev-dependency), with optional
  `funcfield` (`v0.1.0`) gated behind `curve` (default and `no-default-features`
  dependency trees remain unchanged).

## [0.2.0] - 2026-12-16

### Added

- Soft-decision Kötter–Vardy algebraic list decoding in `kv` (`Decoder`,
  `Config`, `Assignment::{Greedy, Proportional, ProportionalFill}`,
  `Budget::{Cost, Sum}`, `UniformRowPolicy`, sparse CSR `SparseView`, dense
  `softmetric::qary::QaryView` decoding, explicit-matrix decoding via
  `decode_matrix_into` / `decode_sparse_matrix_into`, `ExactScore` ranking,
  and factored KV re-encoding)
  ([#13](https://github.com/nanithefkuc/gs-engine/issues/13)).
- General nonuniform multiplicity bivariate interpolation in `interpolation`
  (`Interpolator`, `MultiplicityMatrix`, `MatrixView`, `Multiplicity`) with
  automatic routing across shifted Kötter, triangular module reduction via
  `polymat`, and re-encoding
  ([#13](https://github.com/nanithefkuc/gs-engine/issues/13)).
- Generic-field genus-zero decoding across every `fgf::FieldBuffer` finite
  field: `new`, `new_binary`, and multiplicative coset `new_ntt` constructors on
  `gs::Decoder`, `kv::Decoder`, and `interpolation::Interpolator`, with
  characteristic-exact binomial Hasse arithmetic and `roth_ruckenstein_roots_into`
  support for binary and prime fields
  ([#13](https://github.com/nanithefkuc/gs-engine/issues/13)).
- Hard-decision `gs::Decoder` with `decode_into`, `decode_erasures_into`,
  `decode_batch_into`, `#[cfg(feature = "parallel")] decode_batch_par_into`,
  `Selection`, `CandidateOrder`, `CandidateList`, and `Metrics`
  ([#13](https://github.com/nanithefkuc/gs-engine/issues/13)).
- Unified 12-variant `error::Error`, `params::Limits`, `params::GsParams`,
  `params::InterpolationBounds`, and `params::Resources`
  ([#13](https://github.com/nanithefkuc/gs-engine/issues/13)).
- `simd512` feature forwarding 512-bit SIMD support across `fgf`,
  `butterfly-fft`, `poly-ring`, `polymat`, and `softmetric`
  ([#13](https://github.com/nanithefkuc/gs-engine/issues/13)).
- Criterion benchmarks (`gs`, `kv`, `interpolation`, `batch`), `api/`
  public-surface checking scaffolding, CI/publish workflows, `UNSAFE.md`, and
  unified `justfile` / `scripts/` validation tooling
  ([#13](https://github.com/nanithefkuc/gs-engine/issues/13)).

### Changed

- **Breaking:** Redesigned the crate API around closed facade modules (`error`,
  `params`, `list`, `interpolation`, `gs`, `kv`) and an unstable `internals`
  facade, replacing the `0.1.0` root/plan surface (`GsPlan`, `GsParameters`,
  `DecodeScratch`, `DecodeError`)
  ([#13](https://github.com/nanithefkuc/gs-engine/issues/13)).
- Declare three-component SemVer caret floors on `fgf = "4.5.0"`,
  `butterfly-fft = "2.0.7"`, `poly-ring = "2.3.0"`, `polymat = "1.1.0"`,
  `softmetric = "0.1.0"`, optional `rayon = "1.12.0"`, and dev-dependencies
  `gfm = "2.2.3"` and `wchannel` tag `v0.2.0`
  ([#13](https://github.com/nanithefkuc/gs-engine/issues/13)).

## [0.1.0]

### Added
- Scored decoding: `GsPlan::decode_scored_into(received, scratch, output,
  distances)` returns each accepted candidate together with its exact Hamming
  distance from the received word. `output` matches `decode_into` exactly; the
  caller-owned `distances` buffer is parallel to it (`distances[i]` is the
  mismatch count of `output[i]`), shares the deterministic candidate order, and
  is cleared on entry and on error. The distance is the value the scorer already
  computes internally and previously discarded, so a consumer that needs it —
  for example to combine a punctured-code distance with an extra coordinate —
  no longer re-evaluates every candidate. `decode_into` is unchanged.
- Optional parallel batch decoding behind the new `parallel` feature
  (default-off, requires `std`). `GsPlan::decode_batch_into` decodes several
  received words against one shared immutable plan, spreading the words across
  the Rayon pool above `PARALLEL_BATCH_CROSSOVER` words and decoding in order
  below it. Each word owns its scratch and output buffer, so the jobs are fully
  independent and the result is byte-identical to per-word `decode_into` in
  order, regardless of the thread schedule (`tests/parallel.rs` checks this
  across repeated runs and thread counts). A new `DecodeError::BatchLengthMismatch`
  rejects mismatched `received`/`scratches`/`outputs` slices before any work
  runs. Single-word `decode_into` and the `no_std` core are unchanged when the
  feature is off; on the reference host a 16-word GF16 `n64` batch decodes
- External harness batch comparison: the controller gains a `bench-batch`
  subcommand and a `gs-engine-batch-v1` fixture format (documented in
  `external-bench/fixtures/FORMAT.md`) carrying several received words that
  share one geometry and expected candidate set. `bench-batch` times
  `GsPlan::decode_batch_into` (parallel, shared plan) against per-word
  `decode_into` in order (sequential, shared plan) and against the external
  adapters decoding each word in a separate process — the honest "no batch
  API" baseline for Percy++ and DECODING. `validate` now accepts batch
  fixtures and checks every word decodes to the shared set.
- High-rate re-encoding decode path: `GsPlan` now decodes through a
  factor-reduced Guruswami–Sudan module when the geometry is high-rate and long
  enough. It selects the first `k = w + 1` support points deterministically,
  interpolates a degree-`w` helper `e(X)` through them, shifts the received word
  so those coordinates vanish, and builds the interpolation module over the
  remaining `n - k` points from the reduced interpolant `R̃` and reduced
  vanishing polynomial `G_rem`. The shared re-encoding vanishing polynomial `Psi`
  is a prefactor of every reduced row (characteristic-two Sierpiński parity keeps
  the rows sparse); it is divided back out when reconstructing the full
  interpolation polynomial, whose roots are unshifted by `e(X)` before scoring.
  Transformed and direct paths return byte-identical candidate lists, verified
  against the direct module as a differential oracle, and the warmed changed-word
  path allocates nothing. A conservative pure selector (`select_reencode`,
  rate `k/n >= 3/4` and `n >= 32`) drives automatic use; `GsPlan::with_reencode`
  is the explicit override and `GsPlan::uses_reencode` reports the choice. On the
  reference host the path is up to ~1.4× faster end-to-end at high rate,
  including shift and unshift costs, while tiny and low-rate geometries stay on
  the direct module.
- Nonuniform-multiplicity interpolation problem under `internals`: new
  `MultiplicityPoint` and `InterpolationProblem` types carry a per-point
  multiplicity, the lower set a fast Kötter–Nielsen–Høholdt backend consumes
  directly. `interpolate_reference_nonuniform` is the explicit Hasse-matrix
  oracle for that problem, sharing monomial/constraint enumeration with the
  uniform reference backend and validating every per-point lower set. The
  existing Kötter and weak-Popov module backends remain differential oracles
- Fast Kötter–Nielsen–Høholdt interpolation under `internals`: a
  transformation-matrix KNH backend (`interpolate_fast_knh`,
  `interpolate_fast_knh_into`, `FastKnhScratch`) records the per-point
  elementary updates in an explicit polynomial-matrix transform and applies it
  to the identity basis at the end. It satisfies every Hasse constraint and
  matches the Kötter and module backends on the uniform problem. The classical
  Kötter and weak-Popov paths are retained below the measured crossover; the
  divide-and-conquer combine (`T₂·T₁` via polynomial-matrix multiplication over
  a product tree of vanishing polynomials) is scaffolded for the
  asymptotic speedup.
- External decoder comparison harness: a standalone controller crate
  (`external-bench/controller`) drives separate-process adapters over a frozen
  `.gsf` fixture corpus with a `.gso` result protocol, field-isomorphism
  verification, and a validate/run/aggregate pipeline. Three adapters are
  wired: DECODING (GPL) and Percy++ (GPL) build verified GF(2)-linear GF16
  isomorphisms and agree with `gs-engine` on the complete frozen set;
  Lambdaworks is labelled native-prime and rejects binary fixtures loudly. GPL
  code is linked only into standalone adapter executables and never into the
  MIT crate or the controller.
- Geometry-aware automatic strategy selection: every interpolation, product,
  candidate-scoring, and root-extraction crossover now resolves through pure,
  backend-explicit cost keys in the new `cost` module (`select_interpolation`,
  `select_product`, `select_scoring`, `select_root`, keyed on
  `BackendClass`/`DomainClass`). Selectors perform no CPU detection —
  classification happens once at stage entry — and the parameter search orders
  tuples with the same interpolation/root work model. Explicit strategy
  overrides are unchanged. Crossover values and their measurement provenance
  moved out of source comments into `BENCHMARKS.md`.
- Domain-specialized interpolation for additive-subspace and affine-coset
  domains: the vanishing polynomial `G(X)` is built from the `butterfly-fft`
  subspace polynomial, and the received-word interpolant `R` is computed by an
  inverse transform plus novel-to-monomial conversion (`O(n log n)`) instead
  of incremental Newton interpolation. Both paths produce byte-identical
  module interpolation results. `InterpolationPlan::new_with_domain` selects
  the strategy from the domain; `interpolate_module_into` accepts an optional
  domain to dispatch the transform path. Changed-word decode on an additive
  domain allocates zero after preparation.
- `GsPlan` now precomputes and owns the received-word-independent interpolation
  invariants (domain vanishing polynomial, its powers, module column shifts,
  and the Newton interpolation basis), exposed as `InterpolationPlan`, with
  `GsPlan::prepared_bytes` reporting the bounded prepared memory before a
  decode.
- `interpolate_module_into` plus a reusable `ModuleScratch`, and, under the
  `internals` feature, `DecodeScratch` capacity inspectors for benchmark
  diagnostics.

### Changed
- **Breaking:** polynomial-module reduction now comes from `polymat` instead
  of `gfm`, and `gfm` is no longer a dependency. `InterpolationError::Reduction`
  carries `polymat::ReduceError`; a caller matching that payload imports the
  variant from `polymat`. Module interpolation, its shifts, slab storage, row
  selection, and every decode result are unchanged, and both frozen candidate
  sets still match byte for byte.
- The field, transform, and ring dependencies resolve the releases the whole
  closure resolves: `fgf` from the registry at `=1.2.1`, `butterfly-fft`
  at `=1.0.2`, `poly-ring` at its 1.0 release revision. MSRV is 1.93, the
  floor that field release requires. Coset domains take the transform
  crate's merged `TransformPlan::with_shift`, and length failures surface
  its non-exhaustive `TransformError`. Batch products and exact division
  take the ring's destination-first `multiply_batch_truncated_into` and
  `divide_exact` spellings.
- Root extraction was refined for factor-heavy inputs. The Alekhnovich
  divide-and-conquer leaf now factors the base field through a pooled
  `FieldRootScratch` instead of allocating a fresh factorization workspace per
  leaf, and its modular Frobenius uses characteristic-two squaring
  (`P^2 = sum a_i^2 X^{2i}`) rather than a general product. Forced
  divide-and-conquer root extraction is 30–48% faster across the GF8/GF16
  synthetic and real-`Q` benchmark fixtures with no small-geometry regression.
  Per-family completion and `Q(X,f(X)) == 0` verification are isolated into an
  independent branch step prepared for optional parallel execution, and the
  Roth–Ruckenstein/Alekhnovich crossover is now validated against real
  interpolation polynomials, not only the synthetic four-root product. Output
  root sets, candidate-count bounds, and work/family/scratch failure behavior
  are unchanged.
- `GsPlan::decode_into` is now a streaming path: after preparation and warm-up
  it alternates between different received words with no internal heap
  allocation, executing interpolation, root extraction, and scoring every call.
  Root extraction reuses scratch pools throughout, and the previous hidden
  exact-repeat memoization was removed in favor of this always-on reuse.
- Polynomial products now reuse output buffers, defer normalization to operation
  boundaries, and avoid materializing coefficients outside the requested
  precision. Affine root transforms retain prefix-power, descriptor, product,
  and output storage between calls.
- Weak-Popov interpolation stores rows in one packed slab with cached degree
  and leading-term metadata. Product benchmarks now cover sparse, imbalanced,
  truncated, and batched geometries; interpolation benchmarks report both
  one-shot and reusable module execution.
- Updated `scripts/profiles/2026-08-10-intel-core-ultra-7-258v` records the
  resulting hot-loop instruction and allocation profile on the reference host.
- Replaced aggregate benchmark binaries with Criterion stage and end-to-end
  groups, explicit strategy comparisons, allocation/retained-memory reporting,
  reproducibility metadata, frozen GF8/GF16 candidate fixtures, and external
  decoder source pins.
- Moved shifted weak-Popov row reduction to `gfm::weak_popov`, retaining the
existing polynomial representation, deterministic leading-term order, and
interpolation results.
- Replaced the former `fff` dependency with `fgf` and updated `cafft` to the
shared field types and dispatch backend.

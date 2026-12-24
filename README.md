> [!WARNING]
> This library was made with the help of AI. While the library has tests
> to check for regressions, things may break. Audit the code yourself, or with
> your own agent before using.

> [!WARNING]
> `gs-engine` makes no constant-time guarantee. Interpolation, root extraction,
> and soft-decision assignment branch on data values, and field arithmetic
> comes from variable-time `fgf`. Handling secret keys or payloads requires a
> separate audit.

# gs-engine

Generic-field algebraic list-decoding engine in `#![no_std]` plus `alloc` with
`#![forbid(unsafe_code)]`, supporting both genus-zero Reed–Solomon and optional
multipoint algebraic-geometry (`curve`) evaluation codes `C_L(D, G)`.

`gs-engine` composes [`fgf`](https://github.com/nanithefkuc/fgf),
[`butterfly-fft`](https://github.com/nanithefkuc/butterfly-fft),
[`poly-ring`](https://github.com/nanithefkuc/poly-ring),
[`polymat`](https://github.com/nanithefkuc/polymat), and
[`softmetric`](https://github.com/nanithefkuc/softmetric) to provide:

- **Guruswami–Sudan (`gs`):** checked parameter search, full-support and
  erasure-punctured hard-decision list decoding, multiplicity-weighted Hermite
  GS (`HermiteDecoder`, valid in every characteristic up to the Johnson radius
  with block erasures), and sequential/parallel batch decoding returning
  normalized degree-`< k` message polynomials;
- **Linear-Algebraic List Decoding (`linear`, optional):** unified
  Guruswami–Wang `(s + 1) x (s + 1)` weak-Popov interpolation
  (`interpolation::LinearInterpolator`), Folded Reed–Solomon decoding
  (`gs::DilationDecoder`), and Univariate Multiplicity decoding
  (`gs::DifferentialDecoder`, with `new_certified` enforcing `char(F) >= k`
  and `new_best_effort` reporting exact `list::AffineSubspace` dimensions and
  honest `list::EnumerationStatus` values);
- **Kötter–Vardy (`kv`):** greedy and proportional multiplicity assignment over
  dense (`softmetric::qary::QaryView`) or sparse (`kv::SparseView`) normalized
  log-likelihoods, factored KV re-encoding, and exact 384-bit log-likelihood
  ranking (`list::ExactScore`);
- **General Interpolation (`interpolation`):** minimal `(1, w)`-weighted-degree
  bivariate interpolation `Q(X, Y)` for arbitrary nonuniform CSR multiplicity
  matrices (`MultiplicityMatrix` / `MatrixView`);
- **Algebraic-Geometry Curves (`curve`, optional):** multipoint AG
  Guruswami–Sudan (`curve::GsDecoder`), Kötter–Vardy (`curve::KvDecoder`), and
  curve interpolation (`curve::Interpolator`) over arbitrary `funcfield`
  presentations (`RationalField`, `SimpleExtension`, `RecursiveTower`) via
  exact Riemann–Roch filtrations, local trivialization, and bounded
  valuation-adapted BFS root lifting.

## Installation

The minimum supported Rust version is **1.93** (edition 2024). Use compatible
ecosystem releases so Cargo shares one `fgf` field type across crates:

```toml
[dependencies]
gs-engine = "0.2.0"
fgf = "4.5.0"
poly-ring = "2.3.0"
butterfly-fft = "2.0.7"
softmetric = "0.1.0"
```

For portable `no_std` + `alloc` builds without `std` or SIMD dispatch:

```toml
[dependencies]
gs-engine = { version = "0.2.0", default-features = false }
fgf = { version = "4.5.0", default-features = false, features = ["alloc"] }
poly-ring = { version = "2.3.0", default-features = false, features = ["fft"] }
```

## Examples

### Hard-decision Guruswami–Sudan (`gs::Decoder`)

```rust
use fgf::binary::{AES, Polynomial as BinaryPoly};
use fgf::{Elem, FieldElem, FiniteField};
use gs_engine::gs::{CandidateOrder, Decoder, Selection};
use gs_engine::params::{GsParams, Limits};
use poly_ring::eval::EvaluationDomain;
use poly_ring::poly::Polynomial;

type Gf8 = FiniteField<2, 8, BinaryPoly<{ AES }>>;

let limits = Limits::new(16, 32, 8_192, usize::MAX, usize::MAX, 100_000, 64);
let params = GsParams::search(16, 5, 6, limits)?;
let domain = EvaluationDomain::<Gf8>::additive_subspace(16)?;
let decoder = Decoder::new_binary(domain, params, limits)?
    .with_selection(Selection::WithinRadius)
    .with_candidate_order(CandidateOrder::Distance);

let msg = Polynomial::<Gf8>::from_coefficients(&[
    Elem::<Gf8>::from_raw(3),
    Elem::<Gf8>::from_raw(7),
    Elem::<Gf8>::from_raw(19),
    Elem::<Gf8>::from_raw(2),
    Elem::<Gf8>::from_raw(11),
])?;
let mut received: Vec<_> = decoder.points().iter().map(|&x| msg.evaluate(x)).collect();
for pos in [0, 3, 5, 8, 11, 14] {
    received[pos] = received[pos].add(Elem::<Gf8>::ONE);
}

let mut ws = decoder.workspace()?;
let mut candidates = decoder.candidate_list()?;
let report = decoder.decode_into(&received, &mut ws, &mut candidates)?;
assert!(report.candidates() >= 1);
assert_eq!(candidates.get(0).unwrap().polynomial(), &msg);
# Ok::<(), gs_engine::error::Error>(())
```

### Soft-decision Kötter–Vardy (`kv::Decoder`)

Pass dense `softmetric::qary::QaryView` via `decode_into` or sparse
`kv::SparseView` via `decode_sparse_into`:

```rust
use fgf::binary::{AES, Polynomial as BinaryPoly};
use fgf::{Elem, FieldElem, FiniteField};
use gs_engine::kv::{Assignment, Budget, Config, Decoder, Omitted, SparseSymbol, SparseView};
use gs_engine::params::Limits;
use poly_ring::eval::EvaluationDomain;
use poly_ring::poly::Polynomial;

type Gf8 = FiniteField<2, 8, BinaryPoly<{ AES }>>;

let limits = Limits::new(16, 32, 8_192, usize::MAX, usize::MAX, 100_000, 64);
let domain = EvaluationDomain::<Gf8>::additive_subspace(16)?;
let config = Config::new(5, Budget::Cost(60), Assignment::Greedy);
let decoder = Decoder::new_binary(domain, config, limits)?;

let msg = Polynomial::<Gf8>::from_coefficients(&[
    Elem::<Gf8>::from_raw(4),
    Elem::<Gf8>::from_raw(12),
    Elem::<Gf8>::from_raw(1),
    Elem::<Gf8>::from_raw(9),
    Elem::<Gf8>::from_raw(17),
])?;

let mut offsets = vec![0usize];
let mut entries = Vec::new();
let omitted = vec![Omitted::Background(-6.0); 16];
for (i, &x) in decoder.points().iter().enumerate() {
    let sym = msg.evaluate(x);
    let alt = Elem::<Gf8>::from_raw(sym.to_raw().wrapping_add(1));
    if i < 5 {
        entries.push(SparseSymbol { symbol: sym, log_likelihood: -0.3 });
        entries.push(SparseSymbol { symbol: alt, log_likelihood: 0.0 });
    } else {
        entries.push(SparseSymbol { symbol: sym, log_likelihood: 0.0 });
    }
    offsets.push(entries.len());
}

let sparse = SparseView::<Gf8>::new(&offsets, &entries, &omitted)?;
let mut ws = decoder.workspace()?;
let mut candidates = decoder.candidate_list()?;
let report = decoder.decode_sparse_into(sparse, &mut ws, &mut candidates)?;
assert!(report.certified_candidates() >= 1);
assert_eq!(candidates.get(0).unwrap().polynomial(), &msg);
# Ok::<(), gs_engine::error::Error>(())
```

### General Nonuniform Interpolation (`interpolation::Interpolator`)

```rust
use fgf::binary::{AES, Polynomial as BinaryPoly};
use fgf::{Elem, FieldElem, FiniteField};
use gs_engine::interpolation::{Interpolator, MatrixView, Multiplicity};
use gs_engine::params::{InterpolationBounds, Limits};
use poly_ring::eval::EvaluationDomain;
use poly_ring::poly::BivariatePolynomial;

type Gf8 = FiniteField<2, 8, BinaryPoly<{ AES }>>;

let limits = Limits::new(16, 32, 8_192, usize::MAX, usize::MAX, 100_000, 64);
let domain = EvaluationDomain::<Gf8>::additive_subspace(8)?;
let interp = Interpolator::new_binary(domain, limits)?;

let mut offsets = vec![0usize];
let mut entries = Vec::new();
for i in 0..8usize {
    let s0 = Elem::<Gf8>::from_index((i as u128 * 7 + 1) % 256).unwrap();
    if i < 3 {
        let s1 = Elem::<Gf8>::from_index((i as u128 * 13 + 5) % 256).unwrap();
        let mut row = vec![
            Multiplicity { symbol: s0, multiplicity: 2 },
            Multiplicity { symbol: s1, multiplicity: 1 },
        ];
        row.sort_by_key(|m| m.symbol.to_index());
        entries.extend_from_slice(&row);
    } else {
        entries.push(Multiplicity { symbol: s0, multiplicity: 1 });
    }
    offsets.push(entries.len());
}

let matrix = MatrixView::<Gf8>::new(&offsets, &entries)?;
let bounds = InterpolationBounds::for_cost(2, matrix.cost(), 8)?;
let mut ws = interp.workspace()?;
let mut q = BivariatePolynomial::zero();
let report = interp.interpolate_into(matrix, bounds, &mut ws, &mut q)?;
assert!(report.weighted_degree() <= bounds.weighted_degree());
assert!(!q.is_zero());
# Ok::<(), gs_engine::error::Error>(())
```

## Features

| Feature | Effect |
| --- | --- |
| `default` (`std`, `simd`) | Standard-library integration and runtime-dispatched SIMD kernels |
| `std` | Forwards `std` support across dependencies |
| `simd` | Implies `std`; enables SIMD field, transform, and metric kernels |
| `simd512` | Implies `simd`; forwards 512-bit vector support across dependencies |
| `parallel` | Implies `std`; enables Rayon-backed `decode_batch_par_into` |
| `curve` | Enables `funcfield` and `gfm`, exposing `curve` for multipoint AG list decoding |
| `linear` | Enables `gfm` (independent of `curve`) for Folded-RS and Multiplicity linear-algebraic decoding |
| `internals` | Exposes unstable `internals` calibration and route-forcing facade; no stability promise |

Without default features, the crate builds `#![no_std]` + `alloc` with portable
arithmetic (`new_binary` and `new_ntt` domains remain available).

## Safety, Testing, and Benchmarks

- **Allocation scope:** Warmed `gs::Decoder`, `kv::Decoder`, and
  `interpolation::Interpolator` execute steady-state calls with zero heap
  allocations. `HermiteDecoder`, `LinearInterpolator::new_multiplicity`, and
  `DifferentialDecoder` delegate jet reconstruction to
  `poly_ring::eval::HermitePlan`, which allocates internally.
- **Safety:** `src/` and `benches/` enforce `#![forbid(unsafe_code)]`; test-only
  allocator wrappers are documented in [UNSAFE.md](UNSAFE.md).
- **Benchmarks:** Public latency and throughput measurements, hardware
  provenance, and reproduction instructions live in [BENCHMARKS.md](BENCHMARKS.md).
- **Validation:** See `just --list` (`just validate lint`, `just validate features`,
  `just test tiers`, `just bench help`).

## License

MIT — see [LICENSE](LICENSE).

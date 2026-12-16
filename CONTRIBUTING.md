# Contributing

Contributions start with an Issue and resolve through a linked Pull Request.
`CHANGELOG.md` is a concise user-facing release index following
[Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/), not a decision
or implementation log.

## Branch model

`main` is the stable release line and the default branch. It is a release
pointer only: it takes no direct commits and only merges or fast-forwards onto
a released commit from `v0` through a pull request.

`v0` is the active `0.x` development and integration line. Target all `0.x`
pull requests at `v0`; ordinary pull requests leave `[package] version` in
`Cargo.toml` unchanged and add user-facing entries under `## Unreleased` in
`CHANGELOG.md`.

A `0.x` release prepares its version bump and dated changelog entry on `v0`
(via a dedicated `release/<X.Y.Z>` pull request), merges `v0` into `main`
through a pull request, waits for the `main` push CI run to pass on that exact
commit, and only then tags `vX.Y.Z` on `main` and publishes the GitHub release.
If a future major line (`v1`, etc.) opens, it stays current with the prior line
through forward-merges.

Releases are gated by `.github/workflows/publish.yml`: tags must match `vX.Y.Z`,
be ancestors of `origin/main`, match `Cargo.toml`, have a completed green `main`
push CI run for the exact commit SHA, pass `just validate api`, `just validate
package`, and `just validate publish-dry`, and publish to crates.io via OIDC
under the `release` environment (requiring maintainer approval). Nothing is
published without explicit authorization.

## Pull requests and validation

Run the full validation gate before opening a pull request:

```sh
just doctor
just test
just test tiers
just validate
```

- Pull requests that change the public API must also run `just api-update` and
  commit the regenerated `api/` diff alongside the source change.
- New public items require rustdoc covering summary, errors, panics, layout,
  and ownership contracts.
- The MSRV is Rust 1.93 (edition 2024) and rises only in minor releases, never
  in patch releases.
- Commit subjects use `<type>: <short imperative summary>` (~10 words, ≤72
  characters); touch at most one crate per pull request and declare published
  dependencies with three-component SemVer caret floors.
- Public Issues, PRs, commits, and docs must stand alone without private host
  aliases, local planning references, or benchmark numbers in prose.

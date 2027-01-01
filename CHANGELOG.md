# Changelog

## 0.2.0 - 2027-01-01

Rust engine only. The Blood engine is unchanged and the on-disk format is the same.

### Added

- Published packages: `bloodydb` and `bloodydb-*` on crates.io, the `bloodydb` client on npm,
  and server binaries on GitHub releases.
- Branch ownership is saved to disk and survives a restart.
- Per-tenant API keys (`BLOODYDB_KEYS`) and an admin token (`BLOODYDB_ADMIN_TOKEN`).
- Connection cap and optional per-tenant rate limit; CDC heartbeats and unsubscribe on
  disconnect.
- Directory lock, manifest compaction, reclaiming of expired branches, WAL space reservation.
- `AgentDb` embedded API, `bloodydb skills sync`, `bloodydb bench-recall`.
- AVX-512 distance kernels.
- Library only, not used by the server: Vamana (DiskANN) index, S3-compatible object store,
  contract change plans.

### Changed (breaking)

- `BloodyDbService::flush`, `compact`, `create_branch` and `drop_branch` take a
  `RequestContext`.
- Flushing or compacting `main` over HTTP needs an admin key when authentication is on.
- Creating a `protected_prod` branch needs admin override.
- A malformed `BLOODYDB_KEYS` stops the server from starting.
- A second process cannot open a database that is already open.
- Expired branches are deleted on open and on compaction.
- `GET /v1/contract` has new `indexed_attributes` and `rls_rules` fields. They describe the
  contract; the server does not enforce them as rules.
- Dropping a branch that has child branches is refused (`DbError::BranchHasChildren`). Drop the
  children first.

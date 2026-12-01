# Development

```sh
cargo test --locked --workspace --features vortex-parquet-duckdb/bundled
cargo clippy --locked --workspace --all-targets --features vortex-parquet-duckdb/bundled -- -D warnings
cargo +nightly-2026-11-13 fmt --all
```

Vortex is pinned to develop commit `7b5dc3a10157aaabdca81fca3db76f9ce8eb3769`, using Rust 1.100.0.
The DataFusion adapter comes from the same upstream revision, using DataFusion 56 and Arrow 60.
Parquet's experimental page API stays on 58.4; its nested fallback transfers buffers to Vortex's
Arrow 60 through the Arrow C Data Interface. The DuckDB exporter consumes Vortex arrays directly.
The `bundled` feature builds DuckDB for the adapter tests. It can be omitted when linking against
a prebuilt DuckDB library; see the [adapter instructions](../duckdb/README.md#validation).

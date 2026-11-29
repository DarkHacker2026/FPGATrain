# RTL Reference (Placeholder — Phase 2+)

> **Status:** `PENDING` (Core RTL modules will be documented here sequentially in Phase 2).

All modules in `rtl/` follow:
- Verilog-2001 standard
- `ft_` prefix on all modules and top-level signals
- Synchronous active-high `rst` (never `rst_n` inside `rtl/`)
- Valid/ready streaming handshakes (`in_valid`/`in_ready`, `out_valid`/`out_ready`)
- Exact equivalence to [fixed_point_spec.md](fixed_point_spec.md)

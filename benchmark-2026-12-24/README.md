# Arc B580 benchmark, 2026-12-24

Unattended camera flights with `LARP_BENCH_ROUTE`, fixed time and weather. No driving, missions or shooting.

- `runs.csv`: every run, in order, failed ones included. `low_1pct_fps_without_first_zone` leaves out the first zone, where every run has a 0.2 s hitch right after the world loads.
- `reports/`: the report of each finished run. Fps is the game's own rate, before frame generation.
- `route-b580.json` (runs r*), `route-mix.json` (b*), `route-city.json` (long*). The d* and s* runs used other short routes.
- `long-*-per-minute.csv`: VRAM by pool in the two 33 minute city loops, in MB.

Names: overlap = `LARP_DISPATCH_OVERLAP`, compact = `LARP_CARD_COMPACT=1`, share = `LARP_ALIAS_SHARE`, fgoff = frame generation off. In b2 to b5 the build is v12 unless the name says otherwise.
Builds: `b2561268bf4a` is v0.7.0, `-experimental10` to `-experimental13` are v0.7.0 with my changes.

The stock v0.7.0 runs differ a lot between 02:00 and 06:45 (about 22 and 26 fps in the same zones). I don't know why, so only compare runs that were made close together.
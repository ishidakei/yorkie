# search-declaration fixtures

Captured fixed-depth search ground truth for positions where the
entering-king declaration arises inside the search rather than at the root.
`crates/yorkie-search/tests/declaration_parity.rs` asserts **bestmove, score,
and nodes** exactly for each.

- `one-piece-short.json`: Black's king has entered and Black holds the points
  to declare, but has nine pieces in the enemy camp, one too few. A silver one
  step outside the camp completes the count, and White holds silvers, lances
  and pawns to drop with check, which keeps a declaring side from declaring.

The fixtures were captured from the reference engine with `go depth <D>`,
Threads=1, no book and `usinewgame` before each position, under its default
entering-king rule, the CSA 27-point rule. The test therefore needs a build
whose `entering_king_rule` is `"CSARule27"`.

## Schema

As the other search fixtures:

```json
{
  "sfen": "<position in SFEN>",
  "depth": 16,
  "bestmove": "<USI move>",
  "score": { "mate": 7 },
  "nodes": 35906,
  "pv": ["<m1>", "<m2>", "..."]
}
```

- `score` is either `{ "cp": <N> }` or `{ "mate": <N> }` (mate in N plies),
  from the side to move's perspective.
- `nodes` is cumulative over the whole `go`.
- `pv` is not gated.

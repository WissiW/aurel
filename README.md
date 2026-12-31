# Aurel

Aurel is an Othello AI whose learned evaluation weights (`weights/aurel.q8`) fit in `19,452 bytes` (`19.00 KiB`), `1,879x` smaller than classical pattern tables (`34.85 MiB`). Instead of memorizing millions of board patterns, it uses physics as a shortcut: four steps of a damped wave equation along the eight board lines with symmetry built straight into the math, paired with RTX 5080 GPU tree search and an exact endgame solver (`51.20%` across `2,000` unseen `35 ms/move` games against `16`-thread `Egaroucid L20`).

![Aurel v1.0 vs Egaroucid: 19.00 KiB vs 34.85 MiB learned weights, 51.20% over 2,000 unseen Othello games](assets/aurel-v1-launch-card.png)

## How It Works in Plain English

![How Aurel evaluates a board in 4 wave steps and 64-to-10 symmetry](assets/aurel-wave-steps.gif)

Classical Othello engines need tens of megabytes because they memorize millions of board patterns in a lookup table. Standard neural networks skip that table, yet still spend megabytes relearning basic board geometry from scratch. Aurel shortcuts both:

1. **Wave steps instead of pattern tables:** Think of each stone as dropping a pebble onto the board. In Othello, stones capture along eight straight lines (rows, columns and diagonals). One wave step sends a signal down those straight lines. Running **four steps** lets signals hit other stones and bounce around corners to catch multi-move chain reactions across the board, while damping (like friction in water) settles the ripples into a steady win probability for every empty square.
2. **Symmetry built into the math:** Fold an 8x8 board in half left-to-right, top-to-bottom and diagonally, and all 64 squares collapse into just **10 unique square groups** (for example, all four corners share one group). Straight lines share one wave rule, diagonals share another and swapping Black and White flips the sign. Because the equation never learns the same geometry twice, all learned weights fit in **19.00 KiB** (`19,452 bytes`), stay inside fast on-chip GPU memory on an RTX 5080 and score over a million positions per second during search.

## Sealed 2,000-Game Match Result & Hardware Disclosure

`weights/aurel.q8` (`SHA-256: a4c566ff5e87becccba6cb5a5d852366d7f3c92b87c614cd58f4ff2b1c272527`) was frozen before generating `1,000` fresh canonical 8-ply openings (`seed = 20261228`, 16-way symmetry-disjoint from all development suites). Each opening was played twice with colors reversed (`2,000` games total) at `35 ms/move` with opening books disabled on both sides.

Equal clock is not equal hardware:
- **Aurel v1.0:** NVIDIA RTX 5080 GPU (`sm_120`, 4 blocks/SM 3-term Ozaki FP16 Tensor-Core PDE kernel, `~1.31M` midgame `evals/s`, `~52,000` MCTS visits/move) + Ryzen 7 9800X3D host PUCT + exact endgame root solver (`<= 22` empties).
- **Opponent:** 16-thread `Egaroucid L20` (`Egaroucid -gtp -quiet -nobook -t 16 -movetime 35`, `35 ms/move` search on Ryzen 7 9800X3D, `36,547,114-byte` / `34.85 MiB` pattern table `eval.egev2`).

| Suite | Games | W - D - L | Score (`50%` = even) | Paired 95% CI | Aurel Moves <= 35.0 ms |
|---|---:|---|---:|---|---:|
| **Sealed qualification match** | `2,000` | `962W - 124D - 914L` | **`51.20%`** (`+48` net wins) | **`[50.051%, 52.349%]`** | `51,233 / 51,234` (`99.998%`)* |
| **Solver-off pure-neural check (`--exact-empties 0 --no-mpc`)** | `200` | `91W - 22D - 87L` | **`51.00%`** (`+4` net wins) | `[47.892%, 54.108%]` | `5,043 / 5,043` (`100.0%`) |

*\*One move out of `51,234` (`0.002%`) took `39.10 ms` (`0` search playouts, static fallback) during an OS background CPU spike in Slice 4; Slices 1-3 had `0` overruns across `38,388` moves.*

![Detailed 4-slice score breakdown, zoomed 95% paired CI, and solver-off ablation](assets/aurel-v1-match-card.png)

## Verify All 2,200 Games in 2 Seconds (No GPU Needed)

`scripts/verify_match.py` uses only the Python 3 standard library. It verifies the byte size and SHA-256 of `weights/aurel.q8`, replays every single move of all `2,000` qualification games and `200` solver-off games from the initial 4-disc board under World Othello Federation rules, verifies paired color-swaps against `matches/unseen_1000_openings.txt`, and recomputes the score and paired 95% confidence interval:

```bash
python scripts/verify_match.py
```

## Build & Reproduce

CPU build and full workspace test suite (no CUDA toolkit required):

```bash
cargo build --release --no-default-features
cargo test --workspace --no-default-features -- --test-threads=1
```

CUDA Tensor-Core build (`sm_120` Blackwell by default; set `CUDA_ARCH=sm_89` or `sm_90` for Ada/Hopper):

```bash
CUDA_ARCH=sm_120 cargo build --release
```

Run a paired GTP match against Egaroucid at `35 ms/move`:

```bash
python scripts/match.py \
  --openings matches/unseen_1000_openings.txt --pairs 1000 \
  --time-ms 35 --strict-ms 35 \
  --a "target/release/aurel gtp --model weights/aurel.q8 --loops 4 --threads 16 --batch 336 --time-ms 35 --exact-empties 22 --mpc --host-mcts --wave-mode snap168" \
  --b "Egaroucid -gtp -quiet -nobook -t 16 -movetime 35"
```

## How Every Byte of `aurel.q8` (`19,452 B = 19.00 KiB`) Is Spent

Instead of storing multi-megabyte phase-indexed pattern lookup tables (`eval.egev2` is `36.5 MB`, `1,879x` larger), Aurel evolves a `44`-channel (`H = 22` paired) wave state across the 8x8 board for `K = 4` damped PDE steps with `D4` symmetry-tied 8-ray Green propagation (`r = 8`), zero MLPs, and zero LayerNorm (`40` Q8 tensor records, `562` blocks x `34 B` = `17,344` quantized parameters):

| Component | Representation | Bytes |
|---|---|---:|
| File header (`CRBNQ8v9`, `H = 22`, `R = 8`, `K = 4`, `40` records) | Magic + dimensions | `24 B` |
| Symmetry-aware board, boundary & tactical input encoders (`d_ch = 44`) | Record headers + INT8 blocks (`2 B` FP16 scale + `32 B` codes) | `3,566 B` |
| `K = 4` `D4`-symmetric ray-Green PDE operators, Jeffreys damping & step scales (`r = 8`) | Record headers + low-rank INT8 blocks | `12,564 B` |
| Policy + WDL/margin value readout + 1-ply counterfactual bitboard epilogue | Record headers + INT8 readout blocks | `3,298 B` |
| **Total `weights/aurel.q8`** | **`19.00 KiB` (`19.45 KB` decimal)** | **`19,452 B`** |

## Selected Ablations on Held-Out 400-Game Unseen Suite (`35 ms/move` vs 16T Egaroucid)

| Experiment | Size | Result (`/ 400g`) | Outcome |
|---|---:|---|---|
| FP32 CUDA baseline (`31,161` visits/move) | `19.00 KiB` | `46.75%` (`174W-26D-200L`) | Search-limited |
| Dynamic contempt utility (`--dyn-utility`) | `19.78 KiB` | `15.25%` (`27W-7D-166L` / `200g`) | Rejected (minimax backup distortion) |
| 4-ply root shortlist (`--shortlist-4ply`) | `19.00 KiB` | `41.75%` (`78W-11D-111L` / `200g`) | Rejected (`-8 ms` PUCT budget tax) |
| **`sm_120` 4-blk/SM Ozaki Tensor-Core kernel** | **`19.00 KiB`** | **`50.75%` (`189W-28D-183L`)** | **Kept (`+66.7%` visits -> `51,945/mv`)** |
| Intra-wave dedup / `D4` eval cache / `StateTT` | `19.00 KiB` | `49.38%` / `50.62%` / `49.88%` | Rejected (overhead > hit savings) |
| **Super-teacher DAgger + 3-way WDL corridor soup (`Aurel v1.0`)** | **`19.00 KiB`** | **`51.25%` (`193W-24D-183L`)** | **Frozen for 2,000-game gate (`51.20%`)** |

## Credits & Community Inspiration

Aurel is a clean-room MIT implementation shaped by open experiments shared across the Othello and tiny-physics community:
- `Nyanyan` (Takuto Yamana, [`Nyanyan/Egaroucid`](https://github.com/Nyanyan/Egaroucid)): open-sourcing the world-champion Egaroucid Othello engine.
- `@cirnosad` (Koro, [`evaccorp`](https://github.com/evaccorp)): kicking off the tiny-physics challenge and warning off pure self-play.
- `@Elitedes5` (Delise): boundary-only wave math and weight pruning.
- `@fabrisiq`: tiny pair layers and equation extraction.
- `@Revedelune9`: sub-KB Othello engines and direct weight math.
- `@jrl351`: root + ply-1 GPU batch warmstart.
- `@cirnohappy`: training for win rate over raw disc margin.
- `@doutorjoaovitor`: contracting fixed-point loops.
- `@smochinesp`: looped transformer policy vs value split.
- `@whyarethis`: bounded spherical memory math.
- `@kayh_online` and `@BoopysnekY`: early zero-bulk physics Othello replications.
- `@cMinh08907988`: in-cache GPU kernel benchmarks and open credit note.
- `@ahrazzle`: post-release documentation and CUDA FP16 splitter review ([#1](https://github.com/WissiW/aurel/issues/1)).

Thanks also to [Hermes Agent](https://github.com/NousResearch/hermes-agent).

*If you are credited here and prefer a different handle, link, or removal, open an issue on this repository.*

## License

MIT License (`LICENSE`). All code and `weights/aurel.q8` in this repository were written and trained clean-room from scratch.

#!/usr/bin/env python3
"""Zero-GPU match & artifact verifier for Aurel v1.0 (Python 3 standard library only).

Independently checks:
  1. `weights/aurel.q8` exact byte count (`19,452 B = 19.00 KiB`) and SHA-256 checksum.
  2. Every single move of all 2,000 paired games (`matches/aurel_v1_vs_egaroucid_2000g.jsonl`)
     and 200 pure-neural solver-off games (`matches/aurel_v1_solver_off_200g.jsonl`) against
     independent Othello rules from the initial 4-disc board, including forced passes,
     8-ply opening stems (`matches/unseen_1000_openings.txt`), color-swapped pair integrity,
     and World Othello Federation final disc scores.
  3. Exact win-draw-loss totals, score percentage, and paired-opening 95% confidence interval.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys

EXPECTED_Q8_BYTES = 19452
EXPECTED_Q8_SHA256 = "a4c566ff5e87becccba6cb5a5d852366d7f3c92b87c614cd58f4ff2b1c272527"

MASK64 = (1 << 64) - 1
NOT_A = 0xFEFEFEFEFEFEFEFE
NOT_H = 0x7F7F7F7F7F7F7F7F


def _shift(bb: int, d: int) -> int:
    if d == 1:
        return ((bb & NOT_H) << 1) & MASK64
    if d == -1:
        return (bb & NOT_A) >> 1
    if d == 8:
        return (bb << 8) & MASK64
    if d == -8:
        return bb >> 8
    if d == 9:
        return ((bb & NOT_H) << 9) & MASK64
    if d == 7:
        return ((bb & NOT_A) << 7) & MASK64
    if d == -7:
        return (bb & NOT_H) >> 7
    if d == -9:
        return (bb & NOT_A) >> 9
    raise ValueError(d)


def legal_moves_bb(own: int, opp: int) -> int:
    empty = (~(own | opp)) & MASK64
    moves = 0
    for d in (1, -1, 8, -8, 9, 7, -7, -9):
        x = _shift(own, d) & opp
        for _ in range(5):
            x |= _shift(x, d) & opp
        moves |= _shift(x, d) & empty
    return moves


def flips_for_sq(own: int, opp: int, sq: int) -> int:
    bit = 1 << sq
    if (own | opp) & bit:
        return 0
    flips = 0
    for d in (1, -1, 8, -8, 9, 7, -7, -9):
        line = 0
        cur = _shift(bit, d)
        while cur & opp:
            line |= cur
            cur = _shift(cur, d)
        if cur & own:
            flips |= line
    return flips


def replay_transcript(moves_str: str) -> int:
    """Replays a concatenated 2-char transcript (`e6f4...`) and returns Black's WOF final disc margin."""
    if len(moves_str) % 2 != 0:
        raise ValueError(f"Odd-length transcript: {moves_str!r}")
    black = (1 << 28) | (1 << 35)
    white = (1 << 27) | (1 << 36)
    turn_black = True

    for j in range(0, len(moves_str), 2):
        mv = moves_str[j : j + 2].lower()
        if mv[0] < "a" or mv[0] > "h" or mv[1] < "1" or mv[1] > "8":
            raise ValueError(f"Bad coordinate {mv!r} at ply {j // 2 + 1}")
        sq = (ord(mv[1]) - ord("1")) * 8 + (ord(mv[0]) - ord("a"))
        own, opp = (black, white) if turn_black else (white, black)
        fl = flips_for_sq(own, opp, sq)
        if fl == 0:
            raise ValueError(f"Illegal move {mv!r} at ply {j // 2 + 1}")
        own |= fl | (1 << sq)
        opp &= ~fl
        if turn_black:
            black, white = own, opp
        else:
            white, black = own, opp

        nxt_own, nxt_opp = (white, black) if turn_black else (black, white)
        if legal_moves_bb(nxt_own, nxt_opp) != 0:
            turn_black = not turn_black
        elif legal_moves_bb(own, opp) == 0:
            if j + 2 != len(moves_str):
                raise ValueError(f"Moves continued after game over at ply {j // 2 + 1}")
            break

    if legal_moves_bb(black, white) != 0 or legal_moves_bb(white, black) != 0:
        raise ValueError("Transcript ended before game over")

    b_cnt = black.bit_count()
    w_cnt = white.bit_count()
    diff = b_cnt - w_cnt
    empties = 64 - b_cnt - w_cnt
    return diff + empties * ((1 if diff > 0 else 0) - (1 if diff < 0 else 0))


def verify_weights_sha256(q8_path: Path, expected_sha256: str = EXPECTED_Q8_SHA256) -> dict:
    raw = q8_path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if len(raw) != EXPECTED_Q8_BYTES or sha != expected_sha256:
        raise ValueError(
            f"Weight file mismatch on {q8_path}: got {len(raw)} B sha256={sha}, "
            f"expected {EXPECTED_Q8_BYTES} B sha256={expected_sha256}"
        )
    return {"bytes": len(raw), "kib": round(len(raw) / 1024.0, 2), "sha256": sha}


def verify_suite(jsonl_path: Path, openings: list[str]) -> dict:
    rows = [json.loads(ln) for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(rows) == 0 or len(rows) % 2 != 0:
        raise ValueError(f"Expected non-empty even paired game count in {jsonl_path}, got {len(rows)}")

    wins = draws = losses = 0
    pair_means: list[float] = []
    for k in range(0, len(rows), 2):
        g_b, g_w = rows[k], rows[k + 1]
        if g_b["a_color"] != "b" or g_w["a_color"] != "w":
            raise ValueError(f"Pair {k // 2} missing reversed colors: {g_b['a_color']} / {g_w['a_color']}")
        stem_b, stem_w = g_b["moves"][:16].lower(), g_w["moves"][:16].lower()
        if stem_b != stem_w:
            raise ValueError(f"Pair {k // 2} 8-ply opening mismatch: {stem_b} vs {stem_w}")
        if k // 2 < len(openings):
            exp_stem = openings[k // 2].strip().lower()
            if stem_b != exp_stem:
                raise ValueError(f"Pair {k // 2} stem {stem_b} != opening {exp_stem}")

        pair_pts = 0.0
        for row in (g_b, g_w):
            if row.get("error"):
                raise ValueError(f"Engine error recorded in {jsonl_path}: {row['error']}")
            b_sc = replay_transcript(row["moves"])
            a_sc = b_sc if row["a_color"] == "b" else -b_sc
            if a_sc != int(row["a_score"]):
                raise ValueError(f"Score mismatch: replayed {a_sc} vs recorded {row['a_score']}")
            if a_sc > 0:
                wins += 1
                pair_pts += 1.0
            elif a_sc == 0:
                draws += 1
                pair_pts += 0.5
            else:
                losses += 1
        pair_means.append(0.5 * pair_pts)

    n_games = len(rows)
    n_pairs = len(pair_means)
    mean_p = sum(pair_means) / n_pairs
    var_p = sum((x - mean_p) ** 2 for x in pair_means) / max(1, n_pairs - 1)
    se_p = math.sqrt(var_p / n_pairs)
    ci_lo = round(100.0 * (mean_p - 1.96 * se_p), 3)
    ci_hi = round(100.0 * (mean_p + 1.96 * se_p), 3)
    return {
        "games": n_games,
        "pairs": n_pairs,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "wdl": f"{wins}W-{draws}D-{losses}L",
        "score_pct": round(100.0 * mean_p, 3),
        "paired_ci95_pct": [ci_lo, ci_hi],
    }


def verify_all(repo_root: Path) -> dict:
    w_info = verify_weights_sha256(repo_root / "weights" / "aurel.q8")
    ops = [
        ln.strip()
        for ln in (repo_root / "matches" / "unseen_1000_openings.txt").read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.lstrip().startswith("#")
    ]
    if len(ops) != 1000 or len(set(ops)) != 1000:
        raise ValueError(f"Expected 1,000 unique openings, got {len(ops)} ({len(set(ops))} unique)")
    main_2000 = verify_suite(repo_root / "matches" / "aurel_v1_vs_egaroucid_2000g.jsonl", ops)
    so_200 = verify_suite(repo_root / "matches" / "aurel_v1_solver_off_200g.jsonl", ops[:100])
    return {"weights": w_info, "main_2000g": main_2000, "solver_off_200g": so_200}


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    out = verify_all(root)
    print(json.dumps(out, indent=2))
    print(
        f"\nVERIFIED OK: aurel.q8 ({out['weights']['bytes']} B = {out['weights']['kib']} KiB, sha256={out['weights']['sha256'][:16]}...) | "
        f"2,000g = {out['main_2000g']['score_pct']}% ({out['main_2000g']['wdl']}, 95% paired CI {out['main_2000g']['paired_ci95_pct']}) | "
        f"Solver-off 200g = {out['solver_off_200g']['score_pct']}% ({out['solver_off_200g']['wdl']})"
    )

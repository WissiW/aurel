#!/usr/bin/env python3
"""Paired match between two GTP engines. Standard library only.

Every opening is played twice with colors swapped. The referee below has its own rules
code, so an illegal move by either engine is caught and loses the game.
"""
import argparse, json, math, os, queue, shlex, subprocess, sys, threading, time

DIRS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


class Game:
    """Referee. cells[row][col] is 'b', 'w' or None."""

    def __init__(self):
        self.cells = [[None] * 8 for _ in range(8)]
        self.cells[3][3] = self.cells[4][4] = "w"
        self.cells[3][4] = self.cells[4][3] = "b"
        self.turn = "b"

    def flips(self, r, c, me):
        out = []
        if self.cells[r][c]:
            return out
        for dr, dc in DIRS:
            line, y, x = [], r + dr, c + dc
            while 0 <= y < 8 and 0 <= x < 8 and self.cells[y][x] and self.cells[y][x] != me:
                line.append((y, x))
                y, x = y + dr, x + dc
            if line and 0 <= y < 8 and 0 <= x < 8 and self.cells[y][x] == me:
                out += line
        return out

    def moves(self, me=None):
        me = me or self.turn
        return ["abcdefgh"[c] + str(r + 1) for r in range(8) for c in range(8) if self.flips(r, c, me)]

    def play(self, mv):
        """Plays a legal move, then skips the other side if it has to pass. False if illegal."""
        if len(mv) != 2 or mv[0] not in "abcdefgh" or mv[1] not in "12345678":
            return False
        r, c = int(mv[1]) - 1, "abcdefgh".index(mv[0])
        f = self.flips(r, c, self.turn)
        if not f:
            return False
        for y, x in f + [(r, c)]:
            self.cells[y][x] = self.turn
        other = "w" if self.turn == "b" else "b"
        if self.moves(other):
            self.turn = other
        elif not self.moves(self.turn):
            self.turn = None  # game over
        return True

    def black_score(self):
        flat = [x for row in self.cells for x in row]
        b, w = flat.count("b"), flat.count("w")
        d = b - w
        return d + (64 - b - w) * ((d > 0) - (d < 0))


class EngineError(Exception):
    pass


class Engine:
    def __init__(self, name, cmd, timeout=60):
        self.name, self.timeout = name, timeout
        if os.path.exists(cmd[0]):
            cmd = [os.path.abspath(cmd[0])] + cmd[1:]  # Windows cannot start "a/b.exe"
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1,
            creationflags=0x08000000 if os.name == "nt" else 0,  # no console window
        )
        self.lines = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.proc.stdout:
            self.lines.put(line.strip())
        self.lines.put(None)

    def ask(self, cmd):
        """Sends one command, returns the reply text without the '= '."""
        try:
            self.proc.stdin.write(cmd + "\n")
            self.proc.stdin.flush()
        except OSError as e:
            raise EngineError(f"{self.name} is gone: {e}")
        end = time.monotonic() + self.timeout
        while True:
            try:
                line = self.lines.get(timeout=max(0.01, end - time.monotonic()))
            except queue.Empty:
                raise EngineError(f"{self.name}: no reply to '{cmd}' in {self.timeout} s")
            if line is None:
                raise EngineError(f"{self.name} exited during '{cmd}'")
            if line.startswith("?"):
                raise EngineError(f"{self.name} refused '{cmd}': {line}")
            if line.startswith("="):
                return line[1:].strip().lower()

    def close(self):
        try:
            self.proc.stdin.write("quit\n")
            self.proc.stdin.flush()
            self.proc.wait(2)
        except Exception:
            self.proc.kill()


def wilson(score, n, z=1.959964):
    """95% interval for a score rate; a draw counts as half a win."""
    if n == 0:
        return 0.0, 1.0
    p = score / n
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, mid - half), min(1.0, mid + half)


def elo(p):
    if p <= 0:
        return -math.inf
    if p >= 1:
        return math.inf
    return -400 * math.log10(1 / p - 1)


def play_game(black, white, opening):
    """Returns (black score, moves, error or None, loser color on error)."""
    g, seq = Game(), []
    live = getattr(black, "live", None)
    side = {"b": black, "w": white}
    times = {"b": [], "w": []}
    for e in (black, white):
        e.ask("clear_board")
    while g.turn:
        color = g.turn
        if len(seq) < len(opening):
            mv = opening[len(seq)]
            told = (black, white)
        else:
            try:
                t = time.perf_counter()
                mv = side[color].ask(f"genmove {color}")
                times[color].append(time.perf_counter() - t)
            except EngineError as e:
                return None, seq, times, str(e), color
            told = (side["w" if color == "b" else "b"],)
        if not g.play(mv):
            return None, seq, times, f"{side[color].name} played illegal move '{mv}'", color
        seq.append(mv)
        if live:
            live.move(g, mv, color, None if len(seq) <= len(opening) else times[color][-1] * 1000)
        for e in told:
            try:
                e.ask(f"play {color} {mv}")
            except EngineError as err:
                return None, seq, times, str(err), "b" if e is black else "w"
    return g.black_score(), seq, times, None, None


def load_openings(path):
    out = []
    for line in open(path, encoding="utf-8"):
        line = line.split("#")[0].strip().lower()
        if line:
            out.append([line[i:i + 2] for i in range(0, len(line), 2)])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--a", required=True, help="command line of engine A (the one being measured)")
    ap.add_argument("--b", required=True, help="command line of engine B")
    ap.add_argument("--name-a", default="A")
    ap.add_argument("--name-b", default="B")
    ap.add_argument("--openings", default=os.path.join(os.path.dirname(__file__), "..", "data", "openings.txt"))
    ap.add_argument("--pairs", type=int, default=10, help="openings to use, 2 games each")
    ap.add_argument("--time-ms", type=float, help="agreed budget per move: moves over it are counted")
    ap.add_argument("--out", help="write one JSON line per game")
    a = ap.parse_args()
    openings = load_openings(a.openings)
    if a.pairs > len(openings):
        ap.error(f"only {len(openings)} openings in the file")

    cmds = {"A": shlex.split(a.a), "B": shlex.split(a.b)}
    names = {"A": a.name_a, "B": a.name_b}
    eng = {k: Engine(names[k], cmds[k]) for k in "AB"}
    out = open(a.out, "w", encoding="utf-8") if a.out else None
    live = None
    if os.environ.get("OTHELLO_LIVE"):
        from live_emit import match_run
        live = match_run(os.environ["OTHELLO_LIVE"], a)
    w = d = l = errors = 0
    discs, spent = 0, {"A": [], "B": []}
    try:
        for i, op in enumerate(openings[: a.pairs]):
            for a_color in "bw":
                order = ("A", "B") if a_color == "b" else ("B", "A")
                if live:
                    live.game(w + d + l + 1, a_color)
                    eng[order[0]].live = live  # preserve the ladder's three-argument wrapper
                score, seq, times, err, loser = play_game(eng[order[0]], eng[order[1]], op)
                if err:
                    errors += 1
                    res = -64 if loser == a_color else 64
                    print("ERROR:", err, file=sys.stderr)
                    for k in "AB":  # restart both, their boards may disagree
                        eng[k].close()
                        eng[k] = Engine(names[k], cmds[k])
                else:
                    res = score if a_color == "b" else -score
                discs += res
                w, d, l = w + (res > 0), d + (res == 0), l + (res < 0)
                if live:
                    live.finish_game(res, w, d, l, wilson(w + d / 2, w + d + l))
                for color, k in zip("bw", order):
                    spent[k] += times[color]
                print(f"opening {i + 1:3} {names['A']}={'black' if a_color == 'b' else 'white'} {res:+3}   total {w}W {d}D {l}L", flush=True)
                if out:
                    out.write(json.dumps({"opening": i + 1, "a_color": a_color, "a_score": res, "moves": "".join(seq), "error": err}) + "\n")
    finally:
        if live:
            live.end("stopped" if sys.exc_info()[0] or errors else "complete")
        for e in eng.values():
            e.close()
        if out:
            out.close()
    n = w + d + l
    pts = w + d / 2
    lo, hi = wilson(pts, n)
    print(f"\n{names['A']} vs {names['B']}: {n} games, {w}W {d}D {l}L, score {100 * pts / n:.1f}%, mean disc difference {discs / n:+.1f}")
    print(f"Wilson 95%: {100 * lo:.1f}% to {100 * hi:.1f}%   Elo {elo(pts / n):+.0f} ({elo(lo):+.0f} to {elo(hi):+.0f})")
    for k in "AB":
        t = sorted(1000 * x for x in spent[k])
        if t:
            over = f", over {a.time_ms:g} ms by more than 10%: {sum(x > a.time_ms * 1.1 for x in t)}" if a.time_ms else ""
            print(f"{names[k]}: {len(t)} moves, mean {sum(t) / len(t):.1f} ms, median {t[len(t) // 2]:.1f}, max {t[-1]:.1f}{over}")
    if errors:
        print(f"games lost by error or illegal move: {errors}")
        sys.exit(1)


if __name__ == "__main__":
    main()

//! Slow reference implementation on an 8x8 array. It shares no code with the
//! bitboard core on purpose: it exists only to check it.

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Cell {
    Empty,
    Black,
    White,
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct NaiveBoard {
    pub cells: [[Cell; 8]; 8], // [row][col], row 0 = rank 1, col 0 = file a
    pub turn: Cell,
}

const DIRS: [(i32, i32); 8] = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)];

pub fn other(c: Cell) -> Cell {
    match c {
        Cell::Black => Cell::White,
        Cell::White => Cell::Black,
        Cell::Empty => Cell::Empty,
    }
}

impl NaiveBoard {
    pub fn start() -> Self {
        let mut cells = [[Cell::Empty; 8]; 8];
        cells[3][3] = Cell::White; // d4
        cells[4][4] = Cell::White; // e5
        cells[3][4] = Cell::Black; // e4
        cells[4][3] = Cell::Black; // d5
        NaiveBoard { cells, turn: Cell::Black }
    }

    pub fn flips(&self, row: usize, col: usize) -> Vec<(usize, usize)> {
        let mut all = Vec::new();
        if self.cells[row][col] != Cell::Empty {
            return all;
        }
        let foe = other(self.turn);
        for (dr, dc) in DIRS {
            let mut line = Vec::new();
            let (mut r, mut c) = (row as i32 + dr, col as i32 + dc);
            while (0..8).contains(&r) && (0..8).contains(&c) {
                let cell = self.cells[r as usize][c as usize];
                if cell == foe {
                    line.push((r as usize, c as usize));
                } else {
                    if cell == self.turn {
                        all.append(&mut line);
                    }
                    break;
                }
                r += dr;
                c += dc;
            }
        }
        all
    }

    pub fn moves(&self) -> Vec<(usize, usize)> {
        let mut v = Vec::new();
        for r in 0..8 {
            for c in 0..8 {
                if !self.flips(r, c).is_empty() {
                    v.push((r, c));
                }
            }
        }
        v
    }

    pub fn play(&self, row: usize, col: usize) -> Self {
        let mut n = self.clone();
        for (r, c) in self.flips(row, col) {
            n.cells[r][c] = self.turn;
        }
        n.cells[row][col] = self.turn;
        n.turn = other(self.turn);
        n
    }

    pub fn pass(&self) -> Self {
        let mut n = self.clone();
        n.turn = other(self.turn);
        n
    }

    /// Disc difference for the side to move, empties to the winner.
    pub fn final_score(&self) -> i32 {
        let (mut own, mut foe, mut empty) = (0, 0, 0);
        for c in self.cells.iter().flatten() {
            if *c == Cell::Empty {
                empty += 1
            } else if *c == self.turn {
                own += 1
            } else {
                foe += 1
            }
        }
        match own - foe {
            d if d > 0 => d + empty,
            d if d < 0 => d - empty,
            _ => 0,
        }
    }

    /// Plain minimax without any pruning.
    pub fn minimax(&self) -> i32 {
        let mv = self.moves();
        if mv.is_empty() {
            let p = self.pass();
            return if p.moves().is_empty() { self.final_score() } else { -p.minimax() };
        }
        mv.iter().map(|&(r, c)| -self.play(r, c).minimax()).max().unwrap()
    }
}

/// Same convention as `perft::perft`.
pub fn perft(b: &NaiveBoard, depth: u32) -> u64 {
    if depth == 0 {
        return 1;
    }
    let mv = b.moves();
    if mv.is_empty() {
        let p = b.pass();
        return if p.moves().is_empty() { 1 } else { perft(&p, depth - 1) };
    }
    mv.iter().map(|&(r, c)| perft(&b.play(r, c), depth - 1)).sum()
}

//! Bitboard position. Bit 0 = a1, bit 1 = b1, bit 8 = a2, bit 63 = h8.

#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub struct Board {
    /// Discs of the side to move.
    pub own: u64,
    /// Discs of the other side.
    pub opp: u64,
}

/// Opponent discs that can be jumped horizontally or diagonally (files b to g).
const INNER: u64 = 0x7e7e_7e7e_7e7e_7e7e;

/// Legal moves of `own`, branch free (parallel prefix in 4 axes, both ways).
#[inline(always)]
pub fn legal_moves(own: u64, opp: u64) -> u64 {
    #[inline(always)]
    fn axis(own: u64, mask: u64, s: u32) -> u64 {
        let mut l = mask & (own << s);
        let mut r = mask & (own >> s);
        l |= mask & (l << s);
        r |= mask & (r >> s);
        let ml = mask & (mask << s);
        let mr = ml >> s;
        l |= ml & (l << (2 * s));
        r |= mr & (r >> (2 * s));
        l |= ml & (l << (2 * s));
        r |= mr & (r >> (2 * s));
        (l << s) | (r >> s)
    }
    let h = opp & INNER;
    (axis(own, h, 1) | axis(own, opp, 8) | axis(own, h, 7) | axis(own, h, 9)) & !(own | opp)
}

/// Rays from each square towards higher bits: east, north-west, north, north-east
/// (steps +1, +7, +8, +9). The four other rays are read on the bit-reversed board.
static RAYS: [[u64; 4]; 64] = build_rays();

const fn build_rays() -> [[u64; 4]; 64] {
    let dirs: [(i32, i32); 4] = [(0, 1), (1, -1), (1, 0), (1, 1)];
    let mut t = [[0u64; 4]; 64];
    let mut sq = 0;
    while sq < 64 {
        let mut d = 0;
        while d < 4 {
            let (mut r, mut c) = (sq as i32 / 8 + dirs[d].0, sq as i32 % 8 + dirs[d].1);
            while r < 8 && c >= 0 && c < 8 {
                t[sq][d] |= 1u64 << (r * 8 + c);
                r += dirs[d].0;
                c += dirs[d].1;
            }
            d += 1;
        }
        sq += 1;
    }
    t
}

/// Discs flipped by `own` playing `sq` (0 when the move is illegal). `sq` must be empty.
///
/// Per ray: adding 1 to `opp | !ray` carries through the opponent run and stops on the
/// first other square; if that square is ours, everything below it on the ray flips.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub fn flips(own: u64, opp: u64, sq: u32) -> u64 {
    use core::arch::aarch64::*;
    #[inline(always)]
    unsafe fn up(own: uint64x2_t, opp: uint64x2_t, ray: uint64x2_t, one: uint64x2_t) -> uint64x2_t {
        let stop = vandq_u64(vandq_u64(vaddq_u64(vornq_u64(opp, ray), one), own), ray);
        vandq_u64(vqsubq_u64(stop, one), ray)
    }
    // SAFETY: NEON is part of the aarch64 baseline; each load reads 2 of the 4 rays.
    unsafe {
        let one = vdupq_n_u64(1);
        let hi = RAYS.get_unchecked((sq & 63) as usize).as_ptr();
        let lo = RAYS.get_unchecked((63 - (sq & 63)) as usize).as_ptr();
        let (p, o) = (vdupq_n_u64(own), vdupq_n_u64(opp));
        let (pr, or) = (vdupq_n_u64(own.reverse_bits()), vdupq_n_u64(opp.reverse_bits()));
        let a = vorrq_u64(up(p, o, vld1q_u64(hi), one), up(p, o, vld1q_u64(hi.add(2)), one));
        let b = vorrq_u64(up(pr, or, vld1q_u64(lo), one), up(pr, or, vld1q_u64(lo.add(2)), one));
        (vgetq_lane_u64::<0>(a) | vgetq_lane_u64::<1>(a))
            | (vgetq_lane_u64::<0>(b) | vgetq_lane_u64::<1>(b)).reverse_bits()
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
pub fn flips(own: u64, opp: u64, sq: u32) -> u64 {
    flips_scalar(own, opp, sq)
}

/// Portable version of [`flips`].
#[inline(always)]
pub fn flips_scalar(own: u64, opp: u64, sq: u32) -> u64 {
    #[inline(always)]
    fn up(own: u64, opp: u64, rays: &[u64; 4]) -> u64 {
        rays.iter().fold(0, |acc, &ray| {
            let stop = (opp | !ray).wrapping_add(1) & own & ray;
            acc | stop.saturating_sub(1) & ray
        })
    }
    up(own, opp, &RAYS[(sq & 63) as usize])
        | up(own.reverse_bits(), opp.reverse_bits(), &RAYS[(63 - (sq & 63)) as usize]).reverse_bits()
}

impl Board {
    pub const START: Board = Board { own: 0x0000_0008_1000_0000, opp: 0x0000_0010_0800_0000 };

    #[inline(always)]
    pub fn moves(self) -> u64 {
        legal_moves(self.own, self.opp)
    }

    #[inline(always)]
    pub fn empties(self) -> u64 {
        !(self.own | self.opp)
    }

    #[inline(always)]
    pub fn empty_count(self) -> u32 {
        self.empties().count_ones()
    }

    /// Position after a legal move, seen from the other side.
    #[inline(always)]
    pub fn play(self, sq: u32) -> Board {
        self.apply(sq, flips(self.own, self.opp, sq))
    }

    #[inline(always)]
    pub(crate) fn apply(self, sq: u32, f: u64) -> Board {
        Board { own: self.opp ^ f, opp: self.own ^ f ^ (1 << sq) }
    }

    #[inline(always)]
    pub fn pass(self) -> Board {
        Board { own: self.opp, opp: self.own }
    }

    pub fn is_over(self) -> bool {
        self.moves() == 0 && self.pass().moves() == 0
    }

    /// Disc difference for the side to move at game end. Empties go to the winner.
    #[inline(always)]
    pub fn final_score(self) -> i32 {
        let own = self.own.count_ones() as i32;
        let opp = self.opp.count_ones() as i32;
        let d = own - opp;
        d + d.signum() * (64 - own - opp)
    }

    /// Reads 64 cells (X/x/* = black, O/o = white, anything else = empty), a1 first,
    /// then the side to move, for example `"---...--- X"`.
    pub fn parse(s: &str) -> Option<Board> {
        let cells = s.get(..64)?.as_bytes();
        let (mut x, mut o) = (0u64, 0u64);
        for (i, c) in cells.iter().enumerate() {
            match c {
                b'X' | b'x' | b'*' => x |= 1 << i,
                b'O' | b'o' => o |= 1 << i,
                _ => {}
            }
        }
        match s[64..].trim_start().chars().next()? {
            'X' | 'x' | '*' => Some(Board { own: x, opp: o }),
            'O' | 'o' => Some(Board { own: o, opp: x }),
            _ => None,
        }
    }
}

pub fn square_name(sq: u32) -> String {
    format!("{}{}", (b'a' + (sq % 8) as u8) as char, sq / 8 + 1)
}

pub fn parse_square(s: &str) -> Option<u32> {
    let b = s.trim().as_bytes();
    if b.len() != 2 {
        return None;
    }
    let (c, r) = (b[0].to_ascii_lowercase().wrapping_sub(b'a'), b[1].wrapping_sub(b'1'));
    (c < 8 && r < 8).then_some(r as u32 * 8 + c as u32)
}

/// Iterates over the set bits, lowest first.
#[inline(always)]
pub fn bits(mut b: u64) -> impl Iterator<Item = u32> {
    core::iter::from_fn(move || {
        if b == 0 {
            return None;
        }
        let s = b.trailing_zeros();
        b &= b - 1;
        Some(s)
    })
}

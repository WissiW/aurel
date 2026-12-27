//! Shared transposition table without locks.
//!
//! A slot keeps the full position, xored with the data word, so a torn write or another
//! position in the same slot can never be read as a hit.
use crate::board::Board;
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering::Relaxed};

#[repr(align(32))]
struct Slot {
    own: AtomicU64,
    opp: AtomicU64,
    data: AtomicU64,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Hit {
    pub lower: i32,
    pub upper: i32,
    pub mv: u32, // 64 = none
}

const WAYS: usize = 2; // one 64-byte cache line

pub struct Table {
    slots: Vec<Slot>,
    shift: u32,
    age: AtomicU8,
}

fn pack(lower: i32, upper: i32, mv: u32, empties: u32, age: u8) -> u64 {
    (lower as u8 as u64) | (upper as u8 as u64) << 8 | (mv as u64) << 16 | (empties as u64) << 24 | (age as u64) << 32 | 1 << 40
}

impl Table {
    /// `bits` = log2 of the number of slots (32 bytes each).
    pub fn new(bits: u32) -> Self {
        let bits = bits.clamp(4, 32);
        let mut slots = Vec::with_capacity(1 << bits);
        slots.resize_with(1 << bits, || Slot { own: AtomicU64::new(0), opp: AtomicU64::new(0), data: AtomicU64::new(0) });
        Table { slots, shift: 64 - (bits - 1), age: AtomicU8::new(0) }
    }

    /// Older entries become the first ones to be replaced.
    pub fn new_search(&self) {
        self.age.fetch_add(1, Relaxed);
    }

    #[inline(always)]
    fn bucket(&self, b: Board) -> &[Slot] {
        let h = (b.own ^ 0x9e37_79b9_7f4a_7c15) as u128 * (b.opp ^ 0xd6e8_feb8_6659_fd93) as u128;
        let h = ((h >> 64) as u64 ^ h as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let i = (h >> self.shift) as usize * WAYS;
        &self.slots[i..i + WAYS]
    }

    #[inline(always)]
    pub fn probe(&self, b: Board) -> Option<Hit> {
        for s in self.bucket(b) {
            let d = s.data.load(Relaxed);
            if s.own.load(Relaxed) ^ d == b.own && s.opp.load(Relaxed) ^ d == b.opp && d != 0 {
                return Some(Hit { lower: d as u8 as i8 as i32, upper: (d >> 8) as u8 as i8 as i32, mv: (d >> 16) as u8 as u32 });
            }
        }
        None
    }

    pub fn store(&self, b: Board, mut lower: i32, mut upper: i32, mv: u32, empties: u32) {
        let age = self.age.load(Relaxed);
        let bucket = self.bucket(b);
        let (mut victim, mut worst) = (&bucket[0], i32::MAX);
        for s in bucket {
            let d = s.data.load(Relaxed);
            if d != 0 && s.own.load(Relaxed) ^ d == b.own && s.opp.load(Relaxed) ^ d == b.opp {
                lower = lower.max(d as u8 as i8 as i32);
                upper = upper.min((d >> 8) as u8 as i8 as i32);
                victim = s;
                break;
            }
            let keep = if d == 0 { -1000 } else { (d >> 24) as u8 as i32 - if (d >> 32) as u8 == age { 0 } else { 100 } };
            if keep < worst {
                (victim, worst) = (s, keep);
            }
        }
        let d = pack(lower, upper, mv, empties, age);
        victim.data.store(d, Relaxed);
        victim.own.store(b.own ^ d, Relaxed);
        victim.opp.store(b.opp ^ d, Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stores_merges_and_never_confuses_positions() {
        let t = Table::new(4);
        let b = |i: u64| Board { own: i << 1, opp: i << 20 | 1 };
        t.store(b(1), -64, 10, 5, 9);
        t.store(b(1), -4, 64, 6, 9);
        assert_eq!(t.probe(b(1)), Some(Hit { lower: -4, upper: 10, mv: 6 }));
        for i in 2..200 {
            t.store(b(i), -(i as i32 % 60), i as i32 % 60, 64, 3);
        }
        for i in 2..200 {
            if let Some(h) = t.probe(b(i)) {
                assert_eq!(h.upper, i as i32 % 60);
            }
        }
    }
}

//! Flat, row-major FP32 export in RAYQ8v01, RAYLQ8v1, or CRBNQ8v2 record order.
use std::io::{Cursor, Read};
pub struct Model {
    pub h: usize,
    pub loops: u32,
    pub win_prob: bool,
    pub use_vctx: bool,
    pub use_crbn_v8: bool,
    pub use_crbn_v9: bool,
    pub use_crbn_v10: bool,
    pub data: Vec<f32>,
}
// All finite binary16 numbers, including subnormals, are exact in f32.
fn half(bits: u16) -> Result<f32, String> {
    let e = (bits >> 10) & 31;
    let m = (bits & 1023) as u32;
    let x = match e {
        31 => return Err("nonfinite Q8 scale".into()),
        0 => m as f32 * (1.0 / 16777216.0),
        _ => f32::from_bits(((e as u32 + 112) << 23) | m << 13),
    };
    Ok(if bits & 0x8000 != 0 { -x } else { x })
}
struct Decoder<'a>(Cursor<&'a [u8]>);
impl Decoder<'_> {
    fn bytes<const N: usize>(&mut self) -> Result<[u8; N], String> {
        let mut a = [0; N];
        self.0
            .read_exact(&mut a)
            .map_err(|_| "truncated Q8 model")?;
        Ok(a)
    }
    fn uint(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.bytes()?))
    }
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Gate,
    Looped,
    Carbon,
    CarbonZeroMix,
    CarbonWinProb,
    CarbonV5,
    CarbonV8,
    CarbonV9,
    CarbonV10,
}
impl Model {
    pub fn decode(bytes: &[u8], override_loops: Option<u32>) -> Result<Self, String> {
        let mut d = Decoder(Cursor::new(bytes));
        let kind = match &d.bytes::<8>()? {
            b"RAYQ8v01" => Kind::Gate,
            b"RAYLQ8v1" => Kind::Looped,
            b"CRBNQ8v2" => Kind::Carbon,
            b"CRBNQ8v3" => Kind::CarbonZeroMix,
            b"CRBNQ8v4" => Kind::CarbonWinProb,
            b"CRBNQ8v5" => Kind::CarbonV5,
            b"CRBNQ8v8" => Kind::CarbonV8,
            b"CRBNQ8v9" => Kind::CarbonV9,
            b"CRBNQ810" => Kind::CarbonV10,
            _ => return Err("bad magic".into()),
        };
        let dims = (d.uint()?, d.uint()?);
        let stored = d.uint()?;
        let loops = override_loops.unwrap_or(stored);
        let expected_records = match kind {
            Kind::Gate => 10,
            Kind::Looped => 12,
            Kind::Carbon => 20,
            Kind::CarbonZeroMix | Kind::CarbonWinProb => 19,
            Kind::CarbonV5 => 22,
            Kind::CarbonV8 => 34,
            Kind::CarbonV9 => 40,
            Kind::CarbonV10 => 47,
        };
        if stored == 0 || !(1..=64).contains(&loops) || d.uint()? != expected_records {
            return Err("invalid loop or tensor count".into());
        }
        let (h, r) = match (kind, dims) {
            (Kind::Gate, (24, 8) | (48, 16))
            | (Kind::Looped, (28, 8) | (54, 16))
            | (
                Kind::Carbon
                | Kind::CarbonZeroMix
                | Kind::CarbonWinProb
                | Kind::CarbonV5
                | Kind::CarbonV8
                | Kind::CarbonV9
                | Kind::CarbonV10,
                (22, 8),
            ) => (dims.0 as usize, dims.1 as usize),
            _ => return Err(format!("unsupported (half, r_ch): {dims:?}")),
        };
        let d_ch = 2 * h;
        let sizes: &[usize] = match kind {
            Kind::Carbon | Kind::CarbonZeroMix | Kind::CarbonWinProb => &[
                2,
                11 * d_ch,
                16 * d_ch,
                16 * d_ch,
                10 * d_ch,
                10 * d_ch,
                (3 + h) * 2 * r,
                (6 + h) * 2 * r,
                (6 + h) * 4 * r,
                7 * r * h,
                9 * r * h,
                4 * h * h,
                2 * h * h,
                3 * d_ch,
                h,
                10,
                d_ch,
                d_ch,
                90,
                8,
            ],
            Kind::CarbonV5 => &[
                2,
                11 * d_ch,
                16 * d_ch,
                16 * d_ch,
                10 * d_ch,
                10 * d_ch,
                (3 + h) * 2 * r,
                (6 + h) * 2 * r,
                (6 + h) * 4 * r,
                7 * r * h,
                9 * r * h,
                4 * h * h,
                2 * h * h,
                3 * d_ch,
                h,
                10,
                d_ch,
                d_ch,
                90,
                8,
                3 * d_ch,
                3 * d_ch,
                54,
            ],
            Kind::CarbonV8 => &[
                2,
                11 * d_ch,
                16 * d_ch,
                16 * d_ch,
                10 * d_ch,
                10 * d_ch,
                (3 + h) * 2 * r,
                (6 + h) * 2 * r,
                (6 + h) * 4 * r,
                7 * r * h,
                9 * r * h,
                4 * h * h,
                2 * h * h,
                3 * d_ch,
                h,
                10,
                d_ch,
                d_ch,
                90,
                8,
                3 * d_ch,
                3 * d_ch,
                54,
                3 * d_ch,
                3 * d_ch,
                3 * d_ch,
                (3 + h) * 2 * r,
                (6 + h) * 2 * r,
                (6 + h) * 4 * r,
                7 * r * h,
                9 * r * h,
                3 * d_ch,
                4 * d_ch,
                2 * h * h,
                3 * d_ch,
            ],
            Kind::CarbonV9 => &[
                2,
                11 * d_ch,
                16 * d_ch,
                16 * d_ch,
                10 * d_ch,
                10 * d_ch,
                (3 + h) * 2 * r,
                (6 + h) * 2 * r,
                (6 + h) * 4 * r,
                7 * r * h,
                9 * r * h,
                4 * h * h,
                2 * h * h,
                3 * d_ch,
                h,
                10,
                d_ch,
                d_ch,
                90,
                8,
                3 * d_ch,
                3 * d_ch,
                54,
                3 * d_ch,
                3 * d_ch,
                3 * d_ch,
                (3 + h) * 2 * r,
                (6 + h) * 2 * r,
                (6 + h) * 4 * r,
                7 * r * h,
                9 * r * h,
                3 * d_ch,
                4 * d_ch,
                2 * h * h,
                3 * d_ch,
                16,
                60,
                36,
                5 * d_ch,
                15 * d_ch,
                50,
            ],
            Kind::CarbonV10 => &[
                2,
                11 * d_ch,
                16 * d_ch,
                16 * d_ch,
                10 * d_ch,
                10 * d_ch,
                (3 + h) * 2 * r,
                (6 + h) * 2 * r,
                (6 + h) * 4 * r,
                7 * r * h,
                9 * r * h,
                4 * h * h,
                2 * h * h,
                3 * d_ch,
                h,
                10,
                d_ch,
                d_ch,
                90,
                8,
                3 * d_ch,
                3 * d_ch,
                54,
                3 * d_ch,
                3 * d_ch,
                3 * d_ch,
                (3 + h) * 2 * r,
                (6 + h) * 2 * r,
                (6 + h) * 4 * r,
                7 * r * h,
                9 * r * h,
                3 * d_ch,
                4 * d_ch,
                2 * h * h,
                3 * d_ch,
                16,
                60,
                36,
                5 * d_ch,
                15 * d_ch,
                50,
                10 * h,
                h,
                h,
                10 * h,
                h,
                16,
                8,
            ],
            Kind::Looped => &[
                4 * h,
                8 * h,
                8 * h,
                (2 + h) * 2 * r,
                (4 + h) * 2 * r,
                (4 + h) * 4 * r,
                7 * r * h,
                9 * r * h,
                4 * h * h,
                2 * h * h,
                h,
                2 * h,
            ],
            Kind::Gate => &[
                4 * r,
                8 * r,
                16 * r,
                (2 + 4 * r) * 2 * h,
                (4 + 6 * r) * 2 * h,
                (4 + 6 * r) * 2 * h,
                4 * h * h,
                2 * h * h,
                h,
                2 * h,
            ],
        };
        let mut data = Vec::with_capacity(sizes.iter().sum());
        for (idx, &len) in sizes.iter().enumerate() {
            if matches!(
                kind,
                Kind::CarbonZeroMix
                    | Kind::CarbonWinProb
                    | Kind::CarbonV5
                    | Kind::CarbonV8
                    | Kind::CarbonV9
                    | Kind::CarbonV10
            ) && idx == 12
            {
                data.extend(std::iter::repeat_n(0.0f32, len));
                continue;
            }
            let blocks = len.div_ceil(32);
            if d.uint()? as usize != len || d.uint()? as usize != blocks {
                return Err(format!("bad tensor record: expected {len} elements"));
            }
            for start in (0..len).step_by(32) {
                let scale = half(u16::from_le_bytes(d.bytes()?))?;
                if scale < 0. {
                    return Err("negative Q8 scale".into());
                }
                let codes = d.bytes::<32>()?;
                data.extend(
                    codes
                        .into_iter()
                        .take(len - start)
                        .map(|q| scale * q.cast_signed() as f32),
                );
            }
        }
        if d.0.position() as usize != bytes.len() {
            return Err("trailing model bytes".into());
        }
        Ok(Self {
            h,
            loops,
            win_prob: matches!(
                kind,
                Kind::CarbonWinProb
                    | Kind::CarbonV5
                    | Kind::CarbonV8
                    | Kind::CarbonV9
                    | Kind::CarbonV10
            ),
            use_vctx: matches!(
                kind,
                Kind::CarbonV5 | Kind::CarbonV8 | Kind::CarbonV9 | Kind::CarbonV10
            ),
            use_crbn_v8: matches!(kind, Kind::CarbonV8 | Kind::CarbonV9 | Kind::CarbonV10),
            use_crbn_v9: matches!(kind, Kind::CarbonV9 | Kind::CarbonV10),
            use_crbn_v10: kind == Kind::CarbonV10,
            data,
        })
    }
}

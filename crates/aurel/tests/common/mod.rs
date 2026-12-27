// Independent deterministic Q8 fixture (nonuniform signed weights, tail padding).
pub fn fixture(h: usize, r: usize) -> Vec<u8> {
    if h == 22 {
        let mut bytes = b"CRBNQ8v2".to_vec();
        for n in [h, r, 4, 20] {
            bytes.extend((n as u32).to_le_bytes());
        }
        let d = 2 * h;
        let dims: &[usize] = &[
            2,
            11 * d,
            16 * d,
            16 * d,
            10 * d,
            10 * d,
            (3 + h) * 2 * r,
            (6 + h) * 2 * r,
            (6 + h) * 4 * r,
            7 * r * h,
            9 * r * h,
            4 * h * h,
            2 * h * h,
            3 * d,
            h,
            10,
            d,
            d,
            90,
            8,
        ];
        let mut seed = 27182818u32;
        for (rec_idx, &n) in dims.iter().enumerate() {
            let blocks = n.div_ceil(32);
            bytes.extend((n as u32).to_le_bytes());
            bytes.extend((blocks as u32).to_le_bytes());
            let scale_u16: u16 = match rec_idx {
                0 | 15 => 0x2c00, // 0.0625 for positive lengths / orbit_gain
                13 => 0x2000,     // 0.0078125 for jeffreys rates
                _ => 0x1800,
            };
            for _ in 0..blocks {
                bytes.extend(scale_u16.to_le_bytes());
                for _ in 0..32 {
                    seed ^= seed << 13;
                    seed ^= seed >> 17;
                    seed ^= seed << 5;
                    let raw = (seed >> 24) as u8;
                    let code = if matches!(rec_idx, 0 | 13 | 15) {
                        10 + (raw % 30)
                    } else {
                        raw
                    };
                    bytes.push(code);
                }
            }
        }
        return bytes;
    }
    let looped = matches!(h, 28 | 54);
    let mut bytes = if looped { b"RAYLQ8v1" } else { b"RAYQ8v01" }.to_vec();
    for n in [h, r, 4, if looped { 12 } else { 10 }] {
        bytes.extend((n as u32).to_le_bytes());
    }
    let mut seed = 31415926u32;
    let dims: &[usize] = if looped {
        &[
            4 * h,
            8 * h,
            8 * h,
            2 * r * (h + 2),
            2 * r * (h + 4),
            4 * r * (h + 4),
            7 * r * h,
            9 * r * h,
            4 * h * h,
            2 * h * h,
            h,
            2 * h,
        ]
    } else {
        &[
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
        ]
    };
    for &n in dims {
        let blocks = n.div_ceil(32);
        bytes.extend((n as u32).to_le_bytes());
        bytes.extend((blocks as u32).to_le_bytes());
        for _ in 0..blocks {
            bytes.extend(0x1800u16.to_le_bytes());
            for _ in 0..32 {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                bytes.push((seed >> 24) as u8);
            }
        }
    }
    bytes
}

#[allow(dead_code)]
pub fn carbon_v3_and_v2_zero_mix_pair() -> (Vec<u8>, Vec<u8>) {
    let (h, r, d) = (22usize, 8usize, 44usize);
    let mut v3 = b"CRBNQ8v3".to_vec();
    let mut v2 = b"CRBNQ8v2".to_vec();
    for n in [h, r, 4, 19] {
        v3.extend((n as u32).to_le_bytes());
    }
    for n in [h, r, 4, 20] {
        v2.extend((n as u32).to_le_bytes());
    }
    let dims: &[usize] = &[
        2, 11 * d, 16 * d, 16 * d, 10 * d, 10 * d,
        (3 + h) * 2 * r, (6 + h) * 2 * r, (6 + h) * 4 * r,
        7 * r * h, 9 * r * h, 4 * h * h, 2 * h * h,
        3 * d, h, 10, d, d, 90, 8,
    ];
    let mut seed = 27182818u32;
    for (rec_idx, &n) in dims.iter().enumerate() {
        let blocks = n.div_ceil(32);
        v2.extend((n as u32).to_le_bytes());
        v2.extend((blocks as u32).to_le_bytes());
        if rec_idx != 12 {
            v3.extend((n as u32).to_le_bytes());
            v3.extend((blocks as u32).to_le_bytes());
        }
        let scale_u16: u16 = match rec_idx {
            0 | 15 => 0x2c00,
            12 => 0x0000, // exact zero mix in v2 reference
            13 => 0x2000,
            _ => 0x1800,
        };
        for _ in 0..blocks {
            v2.extend(scale_u16.to_le_bytes());
            if rec_idx != 12 {
                v3.extend(scale_u16.to_le_bytes());
            }
            for _ in 0..32 {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                let raw = (seed >> 24) as u8;
                let code = if rec_idx == 12 {
                    0
                } else if matches!(rec_idx, 0 | 13 | 15) {
                    10 + (raw % 30)
                } else {
                    raw
                };
                v2.push(code);
                if rec_idx != 12 {
                    v3.push(code);
                }
            }
        }
    }
    (v3, v2)
}

#[allow(dead_code)]
pub fn carbon_v5_fixture(zero_ctx: bool) -> (Vec<u8>, Vec<u8>) {
    let (v3, _) = carbon_v3_and_v2_zero_mix_pair();
    let mut v4 = v3.clone();
    v4[..8].copy_from_slice(b"CRBNQ8v4");

    let mut v5 = v4.clone();
    v5[..8].copy_from_slice(b"CRBNQ8v5");
    v5[20..24].copy_from_slice(&22u32.to_le_bytes()); // 19 + 3 = 22 records

    let mut seed = 99887766u32;
    for &n in &[3 * 44usize, 3 * 44usize, 6 * 9usize] {
        let blocks = n.div_ceil(32);
        v5.extend((n as u32).to_le_bytes());
        v5.extend((blocks as u32).to_le_bytes());
        let scale_u16: u16 = if zero_ctx { 0x0000 } else { 0x2000 };
        for _ in 0..blocks {
            v5.extend(scale_u16.to_le_bytes());
            for _ in 0..32 {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                let code = if zero_ctx { 0 } else { (seed >> 24) as u8 };
                v5.push(code);
            }
        }
    }
    (v5, v4)
}

#[allow(dead_code)]
pub fn carbon_v8_fixture() -> Vec<u8> {
    let (v5, _) = carbon_v5_fixture(false);
    let mut v8 = v5;
    v8[..8].copy_from_slice(b"CRBNQ8v8");
    v8[20..24].copy_from_slice(&34u32.to_le_bytes()); // 22 + 12 = 34 records
    let (h, r, d) = (22usize, 8usize, 44usize);
    let extra_dims: &[usize] = &[
        3 * d,
        3 * d,
        3 * d,
        (3 + h) * 2 * r,
        (6 + h) * 2 * r,
        (6 + h) * 4 * r,
        7 * r * h,
        9 * r * h,
        3 * d,
        4 * d,
        2 * h * h,
        3 * d,
    ];
    let mut seed = 55443322u32;
    for (idx, &n) in extra_dims.iter().enumerate() {
        let blocks = n.div_ceil(32);
        v8.extend((n as u32).to_le_bytes());
        v8.extend((blocks as u32).to_le_bytes());
        let scale_u16: u16 = if idx == 8 { 0x2000 } else { 0x1800 };
        for _ in 0..blocks {
            v8.extend(scale_u16.to_le_bytes());
            for _ in 0..32 {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                let raw = (seed >> 24) as u8;
                let code = if idx == 8 { 10 + (raw % 30) } else { raw };
                v8.push(code);
            }
        }
    }
    v8
}

#[allow(dead_code)]
pub fn carbon_v9_and_v10_fixtures(zero_v10_win_ext: bool) -> (Vec<u8>, Vec<u8>) {
    let v8 = carbon_v8_fixture();
    let mut v9 = v8;
    v9[..8].copy_from_slice(b"CRBNQ8v9");
    v9[20..24].copy_from_slice(&40u32.to_le_bytes()); // 34 + 6 = 40 records
    let (h, d) = (22usize, 44usize);
    let v9_dims: &[usize] = &[16, 60, 36, 5 * d, 15 * d, 50];
    let mut seed = 77665544u32;
    for (rec_i, &n) in v9_dims.iter().enumerate() {
        let blocks = n.div_ceil(32);
        v9.extend((n as u32).to_le_bytes());
        v9.extend((blocks as u32).to_le_bytes());
        let scale_u16: u16 = 0x1800;
        let mut idx_el = 0usize;
        for _ in 0..blocks {
            v9.extend(scale_u16.to_le_bytes());
            for _ in 0..32 {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                let mut code = (seed >> 24) as u8;
                // Mask center orbit 9 on w_kin_r12 [10, 6] (rec_i==1) and b_cf_orb [5, 10] (rec_i==5)
                if (rec_i == 1 && (54..60).contains(&idx_el))
                    || (rec_i == 5 && idx_el < 50 && idx_el % 10 == 9)
                {
                    code = 0;
                }
                v9.push(code);
                idx_el += 1;
            }
        }
    }

    let mut v10 = v9.clone();
    v10[..8].copy_from_slice(b"CRBNQ810");
    v10[20..24].copy_from_slice(&47u32.to_le_bytes()); // 40 + 7 = 47 records
    let v10_dims: &[usize] = &[10 * h, h, h, 10 * h, h, 16, 8];
    for (rec_i, &n) in v10_dims.iter().enumerate() {
        let blocks = n.div_ceil(32);
        v10.extend((n as u32).to_le_bytes());
        v10.extend((blocks as u32).to_le_bytes());
        let zero_this = zero_v10_win_ext && rec_i < 2;
        let scale_u16: u16 = if zero_this { 0x0000 } else { 0x1800 };
        for _ in 0..blocks {
            v10.extend(scale_u16.to_le_bytes());
            for _ in 0..32 {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                let code = if zero_this { 0 } else { (seed >> 24) as u8 };
                v10.push(code);
            }
        }
    }
    (v9, v10)
}

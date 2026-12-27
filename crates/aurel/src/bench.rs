use crate::{RayEval, BACKEND};
use othello::{
    board::{bits, Board},
    eval::Evaluator,
};
use std::time::Instant;
fn positions() -> Vec<Board> {
    let mut boards = vec![];
    let mut seed = 17u64;
    while boards.len() < 4096 {
        let mut b = Board::START;
        for ply in 0..32 {
            if b.moves() == 0 {
                b = b.pass();
            }
            let n = b.moves().count_ones();
            if n == 0 {
                break;
            }
            if ply >= 8 && n > 1 {
                boards.push(b);
            }
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            b = b.play(bits(b.moves()).nth(seed as usize % n as usize).unwrap());
        }
    }
    boards
}

pub fn run(model: &RayEval, batch: usize, batches: usize) -> Result<(), String> {
    #[cfg(feature = "cuda")]
    {
        let (sms, blocks) = model.occupancy()?;
        eprintln!(
            "sm_count={sms} max_blocks_per_sm={blocks} max_resident_boards={}",
            sms * blocks
        );
    }
    let boards = positions();
    let (mut p, mut v) = (vec![[0.; 64]; batch], vec![0.; batch]);
    for _ in 0..4 {
        model.eval_batch(&boards[..batch], &mut p, &mut v);
    }
    let start = Instant::now();
    for i in 0..batches {
        let j = (i * batch) % (boards.len() - batch + 1);
        model.eval_batch(&boards[j..j + batch], &mut p, &mut v);
        std::hint::black_box((&p, &v));
    }
    let us = start.elapsed().as_secs_f64() * 1e6 / batches as f64;
    if !p.as_flattened().iter().chain(&v).all(|x| x.is_finite()) {
        return Err("nonfinite benchmark output".into());
    }
    println!("backend={BACKEND} batch={batch} batches={batches} evals/s={:.0} us/eval={:.4} us/batch={us:.3}",batch as f64*1e6/us,us/batch as f64);
    if let Some(mut pipe) = model.pipeline() {
        let slots = pipe.slots();
        if slots > 1 && batches >= slots {
            let mut bufs: Vec<(Vec<[f32; 64]>, Vec<f32>)> = (0..slots)
                .map(|_| (vec![[0.; 64]; batch], vec![0.; batch]))
                .collect();
            for s in 0..slots {
                pipe.submit(s, &boards[..batch]);
            }
            for s in 0..slots {
                let (p, v) = &mut bufs[s];
                pipe.finish(s, p, v);
            }
            let t_p = Instant::now();
            let mut submitted = 0usize;
            let mut retired = 0usize;
            while submitted < slots {
                let j = (submitted * batch) % (boards.len() - batch + 1);
                pipe.submit(submitted, &boards[j..j + batch]);
                submitted += 1;
            }
            while retired < batches {
                let slot = retired % slots;
                {
                    let (p, v) = &mut bufs[slot];
                    pipe.finish(slot, p, v);
                    std::hint::black_box((p, v));
                }
                retired += 1;
                if submitted < batches {
                    let j = (submitted * batch) % (boards.len() - batch + 1);
                    pipe.submit(slot, &boards[j..j + batch]);
                    submitted += 1;
                }
            }
            let us_p = t_p.elapsed().as_secs_f64() * 1e6 / batches as f64;
            println!(
                "backend={BACKEND}_pipe{slots} batch={batch} batches={batches} evals/s={:.0} us/eval={:.4} us/batch={us_p:.3}",
                batch as f64 * 1e6 / us_p,
                us_p / batch as f64
            );
        }
    }
    Ok(())
}

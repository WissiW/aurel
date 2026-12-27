"""Cross-check Rust against the training module on 100 labelled boards per width."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / 'ray_stone'))
sys.path.insert(0, str(HERE.parent / 'boundary_stone'))
sys.path.insert(0, str(HERE.parent / 'carbon2_discovery'))
import train_ray_stone as ref
from train_ray_l1 import RayGateReal, save_rayq8, load_rayq8

from train_ray_looped import RayLoop
from train_ray_l1 import HEADER, RECORD, BLOCK, q8_blocks
import laws_r2
import laws_r3
import laws_r5
import laws_r9
import laws_r11
import laws_r12
import laws_r13
import export_q8 as eq8


@torch.no_grad()
def loop_model(path, dims=None):
    # Quantize independently per record: do not pack across tensor boundaries.
    if dims:
        model = RayLoop(*dims)
        with path.open('wb') as f:
            f.write(HEADER.pack(b'RAYLQ8v1', *dims, 4, 12))
            for param in model.parameters():
                blocks = q8_blocks(param.detach().numpy().ravel())
                f.write(RECORD.pack(param.numel(), len(blocks)))
                blocks.tofile(f)
    with path.open('rb') as f:
        magic, h, r, k, count = HEADER.unpack(f.read(HEADER.size))
        assert magic == b'RAYLQ8v1' and count == 12
        model = RayLoop(h, r, k)
        for param in model.parameters():
            n, blocks = RECORD.unpack(f.read(RECORD.size))
            assert n == param.numel() and blocks == (n+31)//32
            z = np.fromfile(f, dtype=BLOCK, count=blocks)
            v = z['s'].astype(np.float32)[:, None] * z['q']
            param.copy_(torch.from_numpy(v.ravel()[:n]).view_as(param))
        assert not f.read(1)
    return model.eval()


OUT = HERE / 'target' / 'parity'
EXE = HERE / 'target' / 'release' / ('ray-cuda.exe' if os.name == 'nt' else 'ray-cuda')


def make_model(path, h, r):
    # Test both original and widened training code, including the optional
    # even policy tap that new constrained fits normally leave at zero.
    model = (ref.RayStone('ray_gate_real') if h == 24 else RayGateReal(h, r)).eval()
    if h == 48:
        model.policy[h:].normal_(std=.22)
    save_rayq8(model, path, loops=4)
    decoded = load_rayq8(path)
    for name, p in model.named_parameters():
        expected, _ = ref.q8_roundtrip(p.detach().numpy().ravel())
        np.testing.assert_array_equal(getattr(decoded, name).detach().numpy().ravel(), expected)
    model.load_state_dict(decoded.state_dict())
    return model


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exe', type=Path, default=EXE)
    parser.add_argument('--labels', type=Path, default=ROOT / 'data/labels/test_v1.npz')
    parser.add_argument('--model', type=Path, action='append', help='Use deployed weights instead of synthetic fixtures (repeatable)')
    parser.add_argument('--batch', type=int, default=84)
    parser.add_argument('--cpu', action='store_true', help='tighten tolerance to 1e-4')
    args = parser.parse_args()
    tol = 1e-4 if args.cpu else 1e-3
    torch.set_num_threads(1)
    torch.manual_seed(514)
    OUT.mkdir(parents=True, exist_ok=True)
    with np.load(args.labels) as z:
        if len(z['own']) < 100:
            raise ValueError('need at least 100 distinct rows')
        ids = np.linspace(0, len(z['own']) - 1, 100, dtype=int)
        own, opp = z['own'][ids], z['opp'][ids]
        passes = np.flatnonzero((ref.legal(z['own'], z['opp']) == 0) & (ref.legal(z['opp'], z['own']) != 0))
        if len(passes) and not np.isin(ids, passes).any():
            own[-1], opp[-1] = z['own'][passes[0]], z['opp'][passes[0]]
    x = ref.planes(own, opp)
    boards = OUT / 'boards.bin'
    np.stack((own, opp), -1).astype('<u8').tofile(boards)
    if args.model:
        models = []
        for p in args.model:
            mag = p.read_bytes()[:8]
            if mag in (b'CRBNQ8v2', b'CRBNQ8v3', b'CRBNQ8v4', b'CRBNQ8v5', b'CRBNQ8v8', b'CRBNQ8v9', b'CRBNQ810'):
                models.append((p, eq8.load_crbnq8(p)))
            elif mag == b'RAYLQ8v1':
                models.append((p, loop_model(p)))
            else:
                models.append((p, load_rayq8(p).eval()))
    else:
        models = []
        c2_path = OUT / 'carbon22.q8'
        c2_net = laws_r2.build_r2_model('r2_law1_stab_recap').eval()
        c2_net.w_hot.normal_(0.0, 0.25)
        c2_net.w_kin_orbit.normal_(0.0, 0.35)
        eq8.save_crbnq8(c2_net, c2_path, loops=4)
        models.append((c2_path, eq8.load_crbnq8(c2_path)))
        c3_path = OUT / 'carbon22_v3.q8'
        c3_net = laws_r3.build_r3_model('r3_lawA_zero_mix').eval()
        c3_net.w_hot.normal_(0.0, 0.25)
        c3_net.w_kin_orbit.normal_(0.0, 0.35)
        eq8.save_crbnq8(c3_net, c3_path, loops=4)
        models.append((c3_path, eq8.load_crbnq8(c3_path)))
        c4_path = OUT / 'carbon22_v4.q8'
        c4_net = laws_r5.build_r5_model('r5_arm2_decoupled_win').eval()
        c4_net.w_win_cold.data.normal_(0.0, 0.25)
        c4_net.w_win_hot.data.normal_(0.0, 0.30)
        c4_net.w_kin_orbit.data.normal_(0.0, 0.35)
        eq8.save_crbnq8(c4_net, c4_path, loops=4)
        models.append((c4_path, eq8.load_crbnq8(c4_path)))
        c5_path = OUT / 'carbon22_v5.q8'
        c5_net = laws_r9.build_r9_model('r9_arm2_vctx318_k4').eval()
        c5_net.w_win_cold.data.normal_(0.0, 0.25)
        c5_net.w_win_hot.data.normal_(0.0, 0.30)
        c5_net.w_kin_orbit.data.normal_(0.0, 0.35)
        c5_net.w_ctx_pol.data.normal_(0.0, 0.25)
        c5_net.w_ctx_brk.data.normal_(0.0, 0.25)
        c5_net.w_ctx_kin.data.normal_(0.0, 0.25)
        eq8.save_crbnq8(c5_net, c5_path, loops=4)
        models.append((c5_path, eq8.load_crbnq8(c5_path)))
        c8_path = OUT / 'carbon22_v8.q8'
        c8_net = laws_r11.build_r11_model('r11_armD_full_crbnv8').eval()
        c8_net.w_win_cold.data.normal_(0.0, 0.20)
        c8_net.w_win_hot.data.normal_(0.0, 0.25)
        c8_net.w_kin_orbit.data.normal_(0.0, 0.30)
        c8_net.w_ctx_pol.data.normal_(0.0, 0.20)
        c8_net.w_ctx_brk.data.normal_(0.0, 0.20)
        c8_net.w_ctx_kin.data.normal_(0.0, 0.20)
        c8_net.tact_odd.data.normal_(0.0, 0.18)
        c8_net.tact_even.data.normal_(0.0, 0.18)
        c8_net.tact_phi.data.normal_(0.0, 0.18)
        c8_net.u_odd_1.data.normal_(0.0, 0.20)
        c8_net.u_even_1.data.normal_(0.0, 0.20)
        c8_net.gate_1.data.normal_(0.0, 0.20)
        c8_net.ray_odd_1.data.normal_(0.0, 0.15)
        c8_net.ray_even_1.data.normal_(0.0, 0.15)
        c8_net.jeffreys_1_raw.data.normal_(0.0, 0.20)
        c8_net.g_reg.data.normal_(0.5, 0.20)
        c8_net.w_reg.data.normal_(0.0, 0.18)
        c8_net.w_pol_reg.data.normal_(0.0, 0.20)
        eq8.save_crbnq8(c8_net, c8_path, loops=4)
        models.append((c8_path, eq8.load_crbnq8(c8_path)))
        c9_path = OUT / 'carbon22_v9.q8'
        c9_net = laws_r12.build_r12_model('r12_armC_full_crbnv9').eval()
        laws_r12.warm_start_r12(c9_net, c8_net.state_dict())
        c9_net.w_mom_win.data.normal_(0.0, 0.22)
        c9_net.w_kin_r12.data.normal_(0.0, 0.20)
        c9_net.w_kin_r12.data[9].zero_()
        c9_net.w_ctx_kin_r12.data.normal_(0.0, 0.15)
        c9_net.w_cf_base.data.normal_(0.0, 0.18)
        c9_net.w_cf_ctx.data.normal_(0.0, 0.12)
        c9_net.b_cf_orb.data.normal_(0.0, 0.20)
        c9_net.b_cf_orb.data[:, 9].zero_()
        eq8.save_crbnq8(c9_net, c9_path, loops=4)
        models.append((c9_path, eq8.load_crbnq8(c9_path)))
        c10_path = OUT / 'carbon22_v10.q8'
        c10_net = laws_r13.build_r13_model('r13_crbnv10_valpair').eval()
        laws_r13.warm_start_r13(c10_net, c9_net.state_dict())
        c10_net.value.data.normal_(0.0, 0.22)
        c10_net.w_hot.data.normal_(0.0, 0.22)
        c10_net.w_mom_mar.data.normal_(0.0, 0.20)
        c10_net.w_win_orb.data.normal_(0.0, 0.18)
        c10_net.w_win_oe.data.normal_(0.0, 0.18)
        c10_net.w_mar_orb.data.normal_(0.0, 0.18)
        c10_net.w_mar_oe.data.normal_(0.0, 0.18)
        eq8.save_crbnq8(c10_net, c10_path, loops=4)
        models.append((c10_path, eq8.load_crbnq8(c10_path)))
        for h, r in [(24, 8), (48, 16)]:
            path = OUT / f'ray{h}.q8'
            models.append((path, make_model(path, h, r)))
        for h, r in [(28, 8), (54, 16)]:
            path = OUT / f'loop{h}.q8'
            models.append((path, loop_model(path, (h, r))))
    for path, m in models:
        h, r = m.value.numel(), m.u_odd.shape[1] // 2
        for loops in [4, 2]:
            has_mar = bool(getattr(m, 'has_margin', False))
            if has_mar:
                pol, val, mar = m.forward_with_margin(x, None, loops=loops)
            else:
                pol, val = m(x, None, loops=loops)
                mar = None
            cmd = [args.exe.resolve(), 'parity', '--model', path, '--boards', boards,
                   '--loops', str(loops), '--batch', str(args.batch)]
            data = [json.loads(l) for l in subprocess.check_output(cmd, text=True).splitlines()]
            if len(data) != 100 or any(len(row['policy']) != 64 for row in data):
                raise AssertionError('expected 100 rows of 64 logits')
            dv = np.max(np.abs(val.numpy() - np.array([d['value'] for d in data])))
            dp = np.max(np.abs(pol.numpy() - np.array([d['policy'] for d in data])))
            if has_mar:
                dm = np.max(np.abs(mar.numpy() - np.array([d['margin'] for d in data])))
                print(f'{path.name} h={h} r={r} loops={loops} n=100 max value={dv:.9g} margin={dm:.9g} policy={dp:.9g}')
                if not (dv < tol and dm < tol and dp < tol):
                    raise AssertionError(f'absolute error must be < {tol}')
                cmd_nomar = cmd + ['--no-margin']
                data_nm = [json.loads(l) for l in subprocess.check_output(cmd_nomar, text=True).splitlines()]
                if any('margin' in row for row in data_nm):
                    raise AssertionError('--no-margin must strip margin output completely')
                dv_nm = np.max(np.abs(val.numpy() - np.array([d['value'] for d in data_nm])))
                dp_nm = np.max(np.abs(pol.numpy() - np.array([d['policy'] for d in data_nm])))
                print(f'{path.name}[no-margin] h={h} r={r} loops={loops} n=100 max value={dv_nm:.9g} policy={dp_nm:.9g}')
                if not (dv_nm < tol and dp_nm < tol):
                    raise AssertionError(f'--no-margin absolute error must be < {tol}')
            else:
                print(f'{path.name} h={h} r={r} loops={loops} n=100 max value={dv:.9g} policy={dp:.9g}')
                if not (dv < tol and dp < tol):
                    raise AssertionError(f'absolute error must be < {tol}')


if __name__ == '__main__':
    main()

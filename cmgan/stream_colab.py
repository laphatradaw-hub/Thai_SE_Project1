"""
stream_colab.py - จำลองการใช้ CMGAN กับเสียงสด: ป้อนเสียงทีละท่อน โดยไม่ให้โมเดลเห็นเสียงในอนาคต
วัด 3 อย่าง: เวลาต่อท่อน, ความหน่วง (latency), คุณภาพเสียง (PESQ, CSIG, CBAK, COVL, SSNR, STOI)
ต้องรันจากโฟลเดอร์ CMGAN/src

แต่ละรอบ:  [ เสียงเก่า past ][ ท่อนใหม่ chunk ]  -> โมเดล -> ส่งออกเสียงยาวเท่า chunk
- past คือเสียงที่ผ่านไปแล้ว ใช้เป็นบริบท ไม่ทำให้หน่วงเพิ่มจากการรอ แต่ทำให้คำนวณนานขึ้น
- ส่งออกช้ากว่าเสียงเข้า DELAY (50 ms) เพื่อเลี่ยงขอบขวาที่ STFT ไม่แม่น และเชื่อมรอยต่อแบบ crossfade 25 ms
- ปรับความดังจากเสียงในหน้าต่าง past + chunk เท่านั้น (แบบทั้งคลิปใช้ความดังทั้งคลิป ซึ่งเสียงสดทำไม่ได้)
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from joblib import Parallel, delayed

from models.conformer import ConformerBlock
from models.generator import TSCNet
from tools.compute_metrics import compute_metrics
from utils import power_compress, power_uncompress

SR, N_FFT, HOP = 16000, 400, 100
DELAY, FADE = 800, 400                 # 50 ms, 25 ms (หน่วยเป็น sample)
METRICS = ["pesq", "csig", "cbak", "covl", "ssnr", "stoi"]
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ROWS = [0]                             # >0 = แบ่งคำนวณทีละกี่แถว (ใช้เฉพาะทั้งคลิป กัน memory เต็ม)


def load_model(path):
    model = TSCNet(num_channel=64, num_features=N_FFT // 2 + 1).to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()
    for m in model.modules():
        if isinstance(m, ConformerBlock):
            m.forward = lambda x, f=m.forward: torch.cat([f(t) for t in x.split(ROWS[0])]) if ROWS[0] else f(x)
    return model


@torch.no_grad()
def run_model(model, x):
    """ลดเสียงรบกวนของ x (numpy) หนึ่งหน้าต่าง คืนเสียงยาวเท่าเดิม"""
    n = len(x)
    energy = float(np.sum(x.astype(np.float64) ** 2))
    if energy < 1e-10:                 # เงียบสนิท ไม่ต้องคำนวณ
        return np.zeros(n, dtype=np.float32)
    c = (n / energy) ** 0.5
    pad = -n % HOP
    noisy = torch.from_numpy(np.concatenate([x, x[:pad]]) if pad else x).to(device)[None] * c
    win = torch.hamming_window(N_FFT, device=device)
    spec = torch.view_as_real(torch.stft(noisy, N_FFT, HOP, window=win, onesided=True, return_complex=True))
    est_real, est_imag = model(power_compress(spec).permute(0, 1, 3, 2))
    est = power_uncompress(est_real.permute(0, 1, 3, 2), est_imag.permute(0, 1, 3, 2)).squeeze(1)
    out = torch.istft(torch.view_as_complex(est.contiguous()), N_FFT, HOP, window=win, onesided=True)
    return (out[0, :n] / c).cpu().numpy()


def timed(model, x):
    if device.type == "cuda":
        torch.cuda.synchronize()
    t = time.perf_counter()
    y = run_model(model, x)            # .cpu() ข้างในรอ GPU ทำเสร็จแล้ว
    return y, time.perf_counter() - t


def stream(model, x, chunk, past):
    """คืน (เสียงที่ได้, เวลาคำนวณของท่อนเต็ม, ความหน่วงของท่อนเต็ม) หน่วยวินาที"""
    n, out = len(x), np.zeros(len(x), dtype=np.float32)
    ramp = np.linspace(0, 1, FADE, dtype=np.float32)
    tail, proc, lat, free_at, start = None, [], [], 0.0, 0
    while start < n:
        end = min(start + chunk, n)
        last = end == n
        emit_from = max(start - DELAY, 0)
        emit_to = n if last else end - DELAY
        w0 = max(emit_from - past, 0)
        y, dt = timed(model, x[w0:end])
        seg = y[emit_from - w0: emit_to - w0].copy()
        if tail is not None:           # เชื่อมกับท่อนก่อนหน้า
            k = min(FADE, len(seg))
            seg[:k] = tail[:k] * (1 - ramp[:k]) + seg[:k] * ramp[:k]
        out[emit_from:emit_to] = seg
        tail = None if last else y[emit_to - w0: emit_to - w0 + FADE].copy()
        # ท่อนนี้มาครบที่เวลา end ถ้าท่อนก่อนยังไม่เสร็จต้องรอคิว ความหน่วงนับจาก sample แรกที่ส่งออก
        free_at = max(end / SR, free_at) + dt
        if end - start == chunk and w0 == start - DELAY - past:   # นับเวลาเฉพาะท่อนที่หน้าต่างเต็ม
            proc.append(dt)
            lat.append(free_at - emit_from / SR)
        start = end
    return out, proc, lat


def score(clean, x):
    try:
        return [float(v) for v in compute_metrics(clean, x, SR, 0)]
    except Exception:                  # เช่น PESQ หาเสียงพูดในคลิปไม่เจอ
        return [float("nan")] * len(METRICS)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", required=True)
    p.add_argument("--test_dir", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--num_clips", type=int, default=100)
    p.add_argument("--chunks", type=float, nargs="+", default=[0.5, 1, 2], help="วินาที")
    p.add_argument("--pasts", type=float, nargs="+", default=[0, 1], help="วินาที")
    args = p.parse_args()
    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    os.makedirs(args.out_dir, exist_ok=True)

    nd, cd = os.path.join(args.test_dir, "noisy"), os.path.join(args.test_dir, "clean")
    names = sorted(f for f in os.listdir(nd) if f.endswith(".wav"))
    if len(names) > args.num_clips:    # ชุดเดียวกับตอนวัด RTF
        names = [names[i] for i in np.linspace(0, len(names) - 1, args.num_clips).astype(int)]
    noisy = [sf.read(os.path.join(nd, n), dtype="float32")[0] for n in names]
    clean = [sf.read(os.path.join(cd, n), dtype="float32")[0] for n in names]
    print(f"{gpu} | {len(names)} คลิป | เสียงรวม {sum(map(len, noisy)) / SR:.0f} วินาที", flush=True)
    model = load_model(args.model_path)

    # ---- 1) รันโมเดลทุกแบบก่อน (ยังไม่วัดคุณภาพ เพื่อไม่ให้ CPU รบกวนการจับเวลา)
    outs, speed = {"noisy": noisy}, []
    ROWS[0] = 16
    for x in noisy[:3]:
        run_model(model, x)            # อุ่นเครื่อง
    res = [timed(model, x) for x in noisy]
    outs["full"] = [r[0] for r in res]
    speed.append({"config": "full", "rtf": sum(r[1] for r in res) / (sum(map(len, noisy)) / SR)})
    print(f"ทั้งคลิป: RTF {speed[0]['rtf']:.4f}", flush=True)
    ROWS[0] = 0
    for past in args.pasts:
        for chunk in args.chunks:
            key = f"chunk{chunk:g}_past{past:g}"
            C, P = int(chunk * SR), int(past * SR)
            for x in noisy[:3]:
                stream(model, x, C, P)
            res = [stream(model, x, C, P) for x in noisy]
            outs[key] = [r[0] for r in res]
            proc = np.array([t for r in res for t in r[1]])
            lat = np.array([t for r in res for t in r[2]])
            if len(proc) == 0:
                print(f"{key}: คลิปสั้นเกินไป ไม่มีท่อนที่หน้าต่างเต็ม", flush=True)
                speed.append({"config": key, "chunk_s": chunk, "past_s": past, "n_timed": 0})
                continue
            speed.append({"config": key, "chunk_s": chunk, "past_s": past, "n_timed": len(proc),
                          "proc_mean_s": proc.mean(), "proc_p95_s": np.percentile(proc, 95), "proc_max_s": proc.max(),
                          "rtf": proc.mean() / chunk, "late_pct": 100 * (proc > chunk).mean(),
                          "latency_mean_s": lat.mean(), "latency_p95_s": np.percentile(lat, 95)})
            s = speed[-1]
            print(f"{key}: คำนวณเฉลี่ย {s['proc_mean_s']:.3f} วิ/ท่อน | หน่วงเฉลี่ย {s['latency_mean_s']:.2f} วิ"
                  f" | ไม่ทัน {s['late_pct']:.1f}%", flush=True)

    # ---- 2) วัดคุณภาพ
    print("กำลังวัดคุณภาพเสียง...", flush=True)
    keys = list(outs)
    flat = Parallel(n_jobs=-1)(delayed(score)(c, y) for k in keys for c, y in zip(clean, outs[k]))
    val = np.array(flat).reshape(len(keys), len(names), len(METRICS))
    ok = np.isfinite(val).all(axis=(0, 2))   # คลิปที่วัดไม่ได้แม้แต่ค่าเดียว ตัดออกจากทุกแบบ
    print(f"ใช้เฉลี่ย {ok.sum()}/{len(names)} คลิป ตัดออก: {[n for n, o in zip(names, ok) if not o]}")

    per_clip = pd.DataFrame([{"file": n, "config": k, **dict(zip(METRICS, val[i, j]))}
                             for i, k in enumerate(keys) for j, n in enumerate(names)])
    per_clip.to_csv(os.path.join(args.out_dir, "stream_per_clip.csv"), index=False)
    quality = pd.DataFrame(val[:, ok].mean(axis=1), columns=METRICS)
    quality.insert(0, "config", keys)
    summary = quality.merge(pd.DataFrame(speed), on="config", how="left")
    summary["device"], summary["n_clips"] = gpu, int(ok.sum())
    summary.to_csv(os.path.join(args.out_dir, "stream_summary.csv"), index=False)

    # ---- 3) เซฟเสียงตัวอย่าง 3 คลิปไว้ฟังเทียบ
    for j in np.linspace(0, len(names) - 1, min(3, len(names))).astype(int):
        d = os.path.join(args.out_dir, "samples", names[j][:-4])
        os.makedirs(d, exist_ok=True)
        sf.write(os.path.join(d, "clean.wav"), clean[j], SR)
        for k in keys:
            sf.write(os.path.join(d, f"{k}.wav"), outs[k][j], SR)

    print("\n" + summary[["config", "pesq", "stoi", "covl", "proc_mean_s", "proc_p95_s", "late_pct",
                          "latency_mean_s", "latency_p95_s", "rtf"]].round(3).to_string(index=False, na_rep="-"))
    print("เซฟผลที่", args.out_dir)


if __name__ == "__main__":
    main()

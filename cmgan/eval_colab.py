"""
eval_colab.py - ใช้ generator ของ CMGAN ลดเสียงรบกวนชุดทดสอบ แล้ววัด PESQ, CSIG, CBAK, COVL, SSNR, STOI
(ตรรกะเดียวกับ src/evaluation.py ต้นฉบับ แต่ใช้ stft แบบ return_complex ของ torch 2.x
 และวัดค่า noisy (ก่อน enhance) ไว้เทียบด้วย)
ต้องรันจากโฟลเดอร์ CMGAN/src
"""
import argparse
import csv
import os

import numpy as np
import soundfile as sf
import torch
from natsort import natsorted
from tqdm import tqdm

from models import generator
from tools.compute_metrics import compute_metrics
from utils import power_compress, power_uncompress

parser = argparse.ArgumentParser()
parser.add_argument("--model_path", required=True, help="best.pt หรือ CMGAN_epoch_* (state_dict ของ generator)")
parser.add_argument("--test_dir", required=True, help="โฟลเดอร์ที่มี clean/ และ noisy/ ชื่อไฟล์ตรงกัน")
parser.add_argument("--out_csv", required=True)
parser.add_argument("--save_dir", default="", help="ถ้าระบุ จะเซฟไฟล์เสียงที่ enhance แล้ว")
parser.add_argument("--limit", type=int, default=0)
args = parser.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_FFT, HOP = 400, 100
METRICS = ["pesq", "csig", "cbak", "covl", "ssnr", "stoi"]


@torch.no_grad()
def enhance(model, noisy_np, cut_len=16000 * 16):
    noisy = torch.from_numpy(noisy_np).float().unsqueeze(0).to(device)
    c = torch.sqrt(noisy.size(-1) / torch.sum(noisy ** 2.0, dim=-1))
    noisy = torch.transpose(torch.transpose(noisy, 0, 1) * c, 0, 1)
    length = noisy.size(-1)
    frame_num = int(np.ceil(length / 100))
    padded_len = frame_num * 100
    noisy = torch.cat([noisy, noisy[:, : padded_len - length]], dim=-1)
    if padded_len > cut_len:
        bs = int(np.ceil(padded_len / cut_len))
        while 100 % bs != 0:
            bs += 1
        noisy = torch.reshape(noisy, (bs, -1))
    win = torch.hamming_window(N_FFT, device=device)
    spec = torch.view_as_real(torch.stft(noisy, N_FFT, HOP, window=win, onesided=True, return_complex=True))
    spec = power_compress(spec).permute(0, 1, 3, 2)
    est_real, est_imag = model(spec)
    est_real, est_imag = est_real.permute(0, 1, 3, 2), est_imag.permute(0, 1, 3, 2)
    est = power_uncompress(est_real, est_imag).squeeze(1)
    est_audio = torch.istft(torch.view_as_complex(est.contiguous()), N_FFT, HOP, window=win, onesided=True)
    est_audio = est_audio / c
    return torch.flatten(est_audio)[:length].cpu().numpy()


def main():
    model = generator.TSCNet(num_channel=64, num_features=N_FFT // 2 + 1).to(device)
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model.eval()
    noisy_dir, clean_dir = os.path.join(args.test_dir, "noisy"), os.path.join(args.test_dir, "clean")
    names = natsorted(f for f in os.listdir(noisy_dir) if f.endswith(".wav"))
    if args.limit:
        names = names[: args.limit]
    if args.save_dir:
        os.makedirs(args.save_dir, exist_ok=True)
    rows = []
    for name in tqdm(names):
        noisy, sr = sf.read(os.path.join(noisy_dir, name), dtype="float32")
        clean, sr2 = sf.read(os.path.join(clean_dir, name), dtype="float32")
        assert sr == sr2 == 16000, name
        est = enhance(model, noisy)
        if args.save_dir:
            sf.write(os.path.join(args.save_dir, name), est, sr)
        row = {"file": name}
        row.update({f"noisy_{k}": v for k, v in zip(METRICS, compute_metrics(clean, noisy, sr, 0))})
        row.update({f"enh_{k}": v for k, v in zip(METRICS, compute_metrics(clean, est, sr, 0))})
        rows.append(row)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_csv)), exist_ok=True)
    with open(args.out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} ไฟล์ -> {args.out_csv}")
    print(f"{'metric':6s} {'noisy':>8s} {'CMGAN':>8s}")
    for k in METRICS:
        print(f"{k:6s} {np.mean([r['noisy_' + k] for r in rows]):8.3f} {np.mean([r['enh_' + k] for r in rows]):8.3f}")


if __name__ == "__main__":
    main()

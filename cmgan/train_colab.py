"""
train_colab.py - เทรน CMGAN (ruizhecao96/CMGAN) บน GPU ตัวเดียว (Colab T4) พร้อม resume

ต่างจาก src/train.py ต้นฉบับเฉพาะส่วนที่จำเป็น ส่วนโมเดล/loss/optimizer/scheduler เหมือนเดิม:
  - ไม่ใช้ DDP / mp.spawn (GPU เดียว)
  - torch.stft(..., return_complex=True) + view_as_real  (torch 2.x บังคับ return_complex)
  - อ่านไฟล์ด้วย soundfile แทน torchaudio (torchaudio รุ่นใหม่ไม่มี set_audio_backend)
  - one_labels ใช้ขนาด batch จริง (batch สุดท้ายของชุด test อาจไม่เต็ม)
  - เซฟ checkpoint ทุก epoch: last.pt (model+disc+optimizer+scheduler+epoch) ไว้ resume
    และ CMGAN_epoch_{e}_{loss} (state_dict ของ generator แบบเดียวกับต้นฉบับ) + best.pt
ต้องรันจากโฟลเดอร์ CMGAN/src
"""
import argparse
import csv
import logging
import os
import random
import shutil
import time

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from joblib import Parallel, delayed
from natsort import natsorted

from models.generator import TSCNet
from models import discriminator
from utils import power_compress, power_uncompress

parser = argparse.ArgumentParser()
parser.add_argument("--epochs", type=int, default=50)
parser.add_argument("--batch_size", type=int, default=2)
parser.add_argument("--log_interval", type=int, default=500)
parser.add_argument("--decay_epoch", type=int, default=12, help="ลด lr ครึ่งหนึ่งทุก N epoch (StepLR)")
parser.add_argument("--init_lr", type=float, default=5e-4)
parser.add_argument("--cut_len", type=int, default=16000 * 2)
parser.add_argument("--data_dir", type=str, required=True, help="โฟลเดอร์ที่มี train/{clean,noisy} และ test/{clean,noisy}")
parser.add_argument("--save_dir", type=str, required=True, help="โฟลเดอร์เก็บ checkpoint (บน Google Drive)")
parser.add_argument("--loss_weights", type=float, nargs=4, default=[0.1, 0.9, 0.2, 0.05],
                    help="RI, magnitude, time, metric-disc")
parser.add_argument("--num_workers", type=int, default=2)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--max_steps", type=int, default=0, help="จำกัดจำนวน step ต่อ epoch (0 = ทั้งหมด) ไว้ทดสอบเร็ว ๆ")
args = parser.parse_args()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_FFT, HOP = 400, 100


class PairDataset(torch.utils.data.Dataset):
    """เหมือน DemandDataset ของ CMGAN: ไฟล์ชื่อเดียวกันใน clean/ และ noisy/ สุ่มตัด cut_len หรือวนซ้ำถ้าสั้นกว่า"""

    def __init__(self, data_dir, cut_len):
        self.cut_len = cut_len
        self.clean_dir = os.path.join(data_dir, "clean")
        self.noisy_dir = os.path.join(data_dir, "noisy")
        self.names = natsorted(f for f in os.listdir(self.clean_dir) if f.endswith(".wav"))

    def __len__(self):
        return len(self.names)

    def __getitem__(self, idx):
        name = self.names[idx]
        clean, _ = sf.read(os.path.join(self.clean_dir, name), dtype="float32")
        noisy, _ = sf.read(os.path.join(self.noisy_dir, name), dtype="float32")
        clean, noisy = torch.from_numpy(clean), torch.from_numpy(noisy)
        length = len(clean)
        assert length == len(noisy), name
        if length < self.cut_len:
            units = self.cut_len // length
            rem = self.cut_len % length
            clean = torch.cat([clean] * units + [clean[:rem]])
            noisy = torch.cat([noisy] * units + [noisy[:rem]])
        else:
            start = random.randint(0, length - self.cut_len)
            clean = clean[start:start + self.cut_len]
            noisy = noisy[start:start + self.cut_len]
        return clean, noisy, length


def pesq_loss(clean, est, sr=16000):
    try:
        return discriminator.pesq(sr, clean, est, "wb")
    except Exception:
        return -1  # เกิดได้เมื่อช่วงที่ตัดมาเงียบ


def batch_pesq(clean_list, est_list):
    scores = np.array(Parallel(n_jobs=-1)(delayed(pesq_loss)(c, e) for c, e in zip(clean_list, est_list)))
    if -1 in scores:
        return None
    return torch.FloatTensor((scores - 1) / 3.5).to(device)


def stft(x):
    spec = torch.stft(x, N_FFT, HOP, window=torch.hamming_window(N_FFT, device=x.device),
                      onesided=True, return_complex=True)
    return torch.view_as_real(spec)  # รูปแบบ [..., 2] แบบที่ power_compress ต้องการ


def istft(spec_ri):
    spec = torch.view_as_complex(spec_ri.contiguous())
    return torch.istft(spec, N_FFT, HOP, window=torch.hamming_window(N_FFT, device=spec.device), onesided=True)


class Trainer:
    def __init__(self, train_dl, test_dl):
        self.train_dl, self.test_dl = train_dl, test_dl
        self.model = TSCNet(num_channel=64, num_features=N_FFT // 2 + 1).to(device)
        self.disc = discriminator.Discriminator(ndf=16).to(device)
        self.opt_g = torch.optim.AdamW(self.model.parameters(), lr=args.init_lr)
        self.opt_d = torch.optim.AdamW(self.disc.parameters(), lr=2 * args.init_lr)
        self.sch_g = torch.optim.lr_scheduler.StepLR(self.opt_g, step_size=args.decay_epoch, gamma=0.5)
        self.sch_d = torch.optim.lr_scheduler.StepLR(self.opt_d, step_size=args.decay_epoch, gamma=0.5)
        self.start_epoch = 0
        self.best_loss = float("inf")
        os.makedirs(args.save_dir, exist_ok=True)
        self.last_path = os.path.join(args.save_dir, "last.pt")
        self.log_path = os.path.join(args.save_dir, "train_log.csv")
        if os.path.exists(self.last_path):
            ck = torch.load(self.last_path, map_location=device, weights_only=False)  # ไฟล์ของเราเอง
            self.model.load_state_dict(ck["model"])
            self.disc.load_state_dict(ck["discriminator"])
            self.opt_g.load_state_dict(ck["opt_g"])
            self.opt_d.load_state_dict(ck["opt_d"])
            self.sch_g.load_state_dict(ck["sch_g"])
            self.sch_d.load_state_dict(ck["sch_d"])
            self.start_epoch = ck["epoch"] + 1
            self.best_loss = ck.get("best_loss", float("inf"))
            for k in ("python", "numpy", "torch", "cuda"):
                if k in ck.get("rng", {}):
                    try:
                        {"python": random.setstate, "numpy": np.random.set_state,
                         "torch": torch.set_rng_state, "cuda": torch.cuda.set_rng_state_all}[k](ck["rng"][k])
                    except Exception:
                        pass
            logging.info(f"Resume จาก {self.last_path}: เริ่ม epoch {self.start_epoch}")
        else:
            logging.info("ไม่พบ last.pt เริ่มเทรนใหม่")

    def forward(self, clean, noisy):
        c = torch.sqrt(noisy.size(-1) / torch.sum(noisy ** 2.0, dim=-1))
        noisy = torch.transpose(torch.transpose(noisy, 0, 1) * c, 0, 1)
        clean = torch.transpose(torch.transpose(clean, 0, 1) * c, 0, 1)

        noisy_spec = power_compress(stft(noisy)).permute(0, 1, 3, 2)
        clean_spec = power_compress(stft(clean))
        clean_real = clean_spec[:, 0, :, :].unsqueeze(1)
        clean_imag = clean_spec[:, 1, :, :].unsqueeze(1)

        est_real, est_imag = self.model(noisy_spec)
        est_real, est_imag = est_real.permute(0, 1, 3, 2), est_imag.permute(0, 1, 3, 2)
        est_mag = torch.sqrt(est_real ** 2 + est_imag ** 2)
        clean_mag = torch.sqrt(clean_real ** 2 + clean_imag ** 2)
        est_audio = istft(power_uncompress(est_real, est_imag).squeeze(1))
        return dict(est_real=est_real, est_imag=est_imag, est_mag=est_mag, clean_real=clean_real,
                    clean_imag=clean_imag, clean_mag=clean_mag, est_audio=est_audio, clean=clean,
                    one_labels=torch.ones(clean.size(0), device=device))

    def gen_loss(self, o):
        w = args.loss_weights
        fake_metric = self.disc(o["clean_mag"], o["est_mag"])
        loss_gan = F.mse_loss(fake_metric.flatten(), o["one_labels"])
        loss_mag = F.mse_loss(o["est_mag"], o["clean_mag"])
        loss_ri = F.mse_loss(o["est_real"], o["clean_real"]) + F.mse_loss(o["est_imag"], o["clean_imag"])
        n = o["est_audio"].size(-1)
        time_loss = torch.mean(torch.abs(o["est_audio"] - o["clean"][:, :n]))
        return w[0] * loss_ri + w[1] * loss_mag + w[2] * time_loss + w[3] * loss_gan

    def disc_loss(self, o):
        n = o["est_audio"].size(-1)
        est_list = list(o["est_audio"].detach().cpu().numpy())
        clean_list = list(o["clean"].cpu().numpy()[:, :n])
        pesq_score = batch_pesq(clean_list, est_list)
        if pesq_score is None:
            return None
        enh = self.disc(o["clean_mag"], o["est_mag"].detach())
        mx = self.disc(o["clean_mag"], o["clean_mag"])
        return F.mse_loss(mx.flatten(), o["one_labels"]) + F.mse_loss(enh.flatten(), pesq_score)

    def train_step(self, batch):
        clean, noisy = batch[0].to(device), batch[1].to(device)
        o = self.forward(clean, noisy)
        loss = self.gen_loss(o)
        self.opt_g.zero_grad()
        loss.backward()
        self.opt_g.step()
        d = self.disc_loss(o)
        if d is not None:
            self.opt_d.zero_grad()
            d.backward()
            self.opt_d.step()
            d = d.item()
        else:
            d = 0.0
        return loss.item(), d

    @torch.no_grad()
    def test(self):
        self.model.eval()
        self.disc.eval()
        g_tot = d_tot = 0.0
        steps = 0
        for batch in self.test_dl:
            clean, noisy = batch[0].to(device), batch[1].to(device)
            o = self.forward(clean, noisy)
            g_tot += self.gen_loss(o).item()
            d = self.disc_loss(o)
            d_tot += 0.0 if d is None else d.item()
            steps += 1
            if args.max_steps and steps >= args.max_steps:
                break
        return g_tot / steps, d_tot / steps

    def save(self, epoch, val_loss):
        ck = {
            "epoch": epoch, "best_loss": self.best_loss, "args": vars(args),
            "model": self.model.state_dict(), "discriminator": self.disc.state_dict(),
            "opt_g": self.opt_g.state_dict(), "opt_d": self.opt_d.state_dict(),
            "sch_g": self.sch_g.state_dict(), "sch_d": self.sch_d.state_dict(),
            "rng": {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
                    **({"cuda": torch.cuda.get_rng_state_all()} if torch.cuda.is_available() else {})},
        }
        # เขียนไฟล์ชั่วคราวในเครื่องก่อน แล้วค่อยคัดลอกไป Drive (กันไฟล์เสียถ้า Colab หลุดกลางทาง)
        tmp = "/tmp/last.pt" if os.path.isdir("/tmp") else self.last_path + ".tmp"
        torch.save(ck, tmp)
        shutil.copyfile(tmp, self.last_path + ".tmp")
        os.replace(self.last_path + ".tmp", self.last_path)
        gen_path = os.path.join(args.save_dir, f"CMGAN_epoch_{epoch}_{val_loss:.4f}")
        torch.save(self.model.state_dict(), gen_path)
        if val_loss < self.best_loss:
            self.best_loss = val_loss
            torch.save(self.model.state_dict(), os.path.join(args.save_dir, "best.pt"))
            ck["best_loss"] = val_loss
            torch.save(ck, tmp)
            shutil.copyfile(tmp, self.last_path + ".tmp")
            os.replace(self.last_path + ".tmp", self.last_path)
            logging.info(f"best.pt อัปเดต (val gen loss {val_loss:.4f})")

    def train(self):
        new_log = not os.path.exists(self.log_path)
        for epoch in range(self.start_epoch, args.epochs):
            self.model.train()
            self.disc.train()
            t0 = time.time()
            g_sum = d_sum = 0.0
            steps = 0
            for step, batch in enumerate(self.train_dl, 1):
                g, d = self.train_step(batch)
                g_sum += g
                d_sum += d
                steps = step
                if step % args.log_interval == 0:
                    logging.info(f"Epoch {epoch} Step {step}/{len(self.train_dl)} loss {g:.4f} disc {d:.4f}")
                if args.max_steps and step >= args.max_steps:
                    break
            val_g, val_d = self.test()
            lr = self.opt_g.param_groups[0]["lr"]
            self.sch_g.step()
            self.sch_d.step()
            mins = (time.time() - t0) / 60
            logging.info(f"== Epoch {epoch} เสร็จ ({mins:.1f} นาที) train {g_sum / steps:.4f} | val gen {val_g:.4f} disc {val_d:.4f} | lr {lr:.2e}")
            with open(self.log_path, "a", newline="") as f:
                w = csv.writer(f)
                if new_log:
                    w.writerow(["epoch", "train_gen_loss", "train_disc_loss", "val_gen_loss", "val_disc_loss", "lr", "minutes"])
                    new_log = False
                w.writerow([epoch, g_sum / steps, d_sum / steps, val_g, val_d, lr, round(mins, 1)])
            self.save(epoch, val_g)


def main():
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    print(vars(args))
    print("device:", device, torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
    train_ds = PairDataset(os.path.join(args.data_dir, "train"), args.cut_len)
    test_ds = PairDataset(os.path.join(args.data_dir, "test"), args.cut_len)
    print(f"train {len(train_ds)} ไฟล์ | test(validation) {len(test_ds)} ไฟล์")
    kw = dict(batch_size=args.batch_size, pin_memory=torch.cuda.is_available(), num_workers=args.num_workers)
    train_dl = torch.utils.data.DataLoader(train_ds, shuffle=True, drop_last=True, **kw)
    test_dl = torch.utils.data.DataLoader(test_ds, shuffle=False, drop_last=False, **kw)
    Trainer(train_dl, test_dl).train()


if __name__ == "__main__":
    main()

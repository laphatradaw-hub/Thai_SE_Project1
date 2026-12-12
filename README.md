# Thai Speech Enhancement (Thai SE)

โค้ดเตรียมข้อมูลและเทรนโมเดล baseline สำหรับโครงงานลดเสียงรบกวนในเสียงพูดภาษาไทย
ข้อมูลเสียงไม่ได้เก็บใน repo นี้ (ดู `.gitignore`) เก็บเฉพาะโค้ดและรายชื่อไฟล์ที่ใช้ทำซ้ำได้

## ข้อมูล
| ชุด | ที่มา | จำนวน | noise |
|---|---|---|---|
| train | Common Voice Thai 26.0 `train.tsv` | 8,000 | DEMAND, SNR 0/5/10/15 dB, seed 101 |
| val | Common Voice Thai 26.0 `dev.tsv` | 1,000 | DEMAND, seed 202 |
| test | Common Voice Thai 26.0 `test.tsv` | 1,000 | DEMAND, seed 303 |
| test1106 | ชุดทดสอบเดิม (`manifest_1106.csv`) | 1,106 | DEMAND, seed 42 (ใช้วัดผลสุดท้าย) |

- คลิปยาว 2–10 วินาที, wav 16 kHz mono, สุ่มด้วย `random_state=42`
- ผู้พูดไม่ซ้ำกันข้ามชุด และไม่ซ้ำกับผู้พูด/คลิปในชุด 1,106
- noise: DEMAND 8 สภาพแวดล้อม (DKITCHEN, NPARK, OOFFICE, PCAFETER, PSTATION, STRAFFIC, TCAR, TMETRO) 16 ช่องไมค์ต่อสภาพแวดล้อม

## โครงสร้าง repo
```
data_prep/
  prepare_cv10k.ipynb     สุ่ม 10k คลิปจาก corpus, แปลงเป็น wav 16k, ตรวจ speaker leakage, ผสม noise ให้ test, สร้าง scp
  mix_noise.py            ผสม clean + DEMAND ที่ SNR เป้าหมาย (ใช้กับทุกชุด)
  make_scp.py             สร้าง scp สำหรับ FlowSE
  make_cmgan_data.ipynb   ผสม noise ให้ train/val แล้วจัดโฟลเดอร์แบบ CMGAN + zip สำหรับ Colab
cmgan/
  train_cmgan_colab.ipynb เทรน CMGAN baseline บน Colab T4 (checkpoint ลง Drive ทุก epoch, resume ได้)
  train_colab.py          สคริปต์เทรน (ฝังอยู่ในโน้ตบุ๊กแล้ว เก็บแยกไว้ดู diff ง่าย)
  eval_colab.py           วัด PESQ / CSIG / CBAK / COVL / SSNR / STOI
configs/flowse/train_ft.yaml   config fine-tune FlowSE กับ cv10k
datalist/cv10k/           scp/json สำหรับ FlowSE (path สัมพัทธ์กับโฟลเดอร์โปรเจกต์)
splits/                   รายชื่อคลิปของแต่ละชุด และ noise/SNR ของชุด test
```

## ทำซ้ำ
1. ดาวน์โหลด Common Voice Thai 26.0 (`cv-corpus-26.0-2026-06-12-th.zip`) และ DEMAND 16 kHz (`demand_16k/demand_16k/<ENV>/...`) มาไว้ในโฟลเดอร์โปรเจกต์ พร้อม `manifest_1106.csv`
2. รัน `data_prep/prepare_cv10k.ipynb` (ต้องมี ffmpeg) จากโฟลเดอร์โปรเจกต์ ได้ `cv10k/wav16k/{train,val,test}`, `cv10k/test_noisy/` และ `datalist/cv10k/`
3. รัน `data_prep/make_cmgan_data.ipynb` ได้ `cmgan_data/` และ `cmgan_data.zip`
4. อัปโหลด `cmgan_data.zip` ไป `MyDrive/Project1_Thai_SE/data/` แล้วเปิด `cmgan/train_cmgan_colab.ipynb` ใน Colab (T4)

โน้ตบุ๊กใน `data_prep/` import `mix_noise.py` และเรียก `make_scp.py` จากโฟลเดอร์ที่รัน ให้วางไฟล์เหล่านี้ไว้ระดับเดียวกับโฟลเดอร์ข้อมูล (หรือคัดลอกออกมาจาก `data_prep/`)

## อ้างอิง
- Common Voice (Mozilla), CC0
- DEMAND: Thiemann et al., 2013
- CMGAN: Cao, Abdulatif, Yang, "CMGAN: Conformer-based Metric GAN for Speech Enhancement", Interspeech 2022 — https://github.com/ruizhecao96/CMGAN
- FlowSE — https://github.com/Honee-W/FlowSE

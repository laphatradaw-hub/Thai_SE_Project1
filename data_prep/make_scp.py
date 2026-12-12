# -*- coding: utf-8 -*-
"""
สร้างไฟล์ .scp สำหรับ fine-tune FlowSE (Honee-W/FlowSE) จากชุด Common Voice Thai 10,000 คลิป (80/10/10)

รูปแบบเหมือน cell 12 ในโน้ตบุ๊กเดิม (ที่สร้าง datalist/ft/*.scp):
  clean_*.scp  : "<path ไฟล์ wav> <ความยาววินาที>" บรรทัดละไฟล์ (แยกด้วยช่องว่าง 1 ตัว -> path ห้ามมีช่องว่าง)
  noise.scp    : "<path ไฟล์ noise wav>" บรรทัดละไฟล์
  rir_dummy.scp: บรรทัดเดียว ไม่ถูกเปิดอ่าน (p3-p6 = 0)
  text_empty.json: {}  (โหมด wotext)

หมายเหตุ: FlowSE ผสม noise เข้ากับ clean เองตอนฝึก (on-the-fly จาก noise.scp)
ดังนั้นการฝึกใช้แค่ไฟล์ clean + noise ไฟล์ noisy ที่ mix ไว้แล้ว (จาก mix_noise.py) ใช้ตอนวัดผล test เท่านั้น

ข้อมูลเข้าแต่ละ split ใส่ได้ 2 แบบ:
  1) โฟลเดอร์ที่มีไฟล์เสียง (.wav/.mp3/.flac) ค้นหาทุกโฟลเดอร์ย่อย
  2) ไฟล์ manifest .csv/.tsv ที่มีคอลัมน์ path ของไฟล์ clean
     (ค้นชื่อคอลัมน์อัตโนมัติ: wav_path, clean_path, path, audio_path, filepath, file หรือระบุเองด้วย --path_col)

ตัวอย่าง (Windows ใช้ / หรือ \\ ก็ได้ สคริปต์จะแปลงเป็น / ให้):
  python make_scp.py ^
      --train D:/cv10k/train --val D:/cv10k/val --test D:/cv10k/test ^
      --noise_dir D:/demand_16k ^
      --out_dir C:/FlowSE/datalist/cv10k

  # ถ้าไฟล์เป็น mp3 (Common Voice ดั้งเดิม) ให้แปลงเป็น wav 16kHz mono ก่อน (ต้องมี ffmpeg):
  python make_scp.py --train D:/cv10k/train ... --convert_to D:/cv10k_wav16k

  # ถ้าสร้างบน Windows แต่จะฝึกบน Colab ให้เปลี่ยน prefix ของ path:
  python make_scp.py ... --replace D:/cv10k=/content/cv10k --replace D:/demand_16k=/content/demand_16k

  # ถ้ามี noisy test ที่ mix แล้ว (manifest ของ mix_noise.py มีคอลัมน์ noisy_path, clean_path)
  # จะได้ test_noisy.json (ใช้เป็น infer.datareader.mix_json) และ test_pairs.csv (ใช้กับ compute_wer/compute_ter)
  python make_scp.py ... --test_noisy_manifest D:/cv10k/test_noisy/manifest.csv
"""
import argparse, csv, glob, json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

AUDIO_EXT = (".wav", ".flac", ".mp3")
PATH_COLS = ["wav_path", "clean_path", "path", "audio_path", "filepath", "file", "filename"]
DUR_COLS = ["duration_sec", "duration", "dur"]


def norm(p):
    return os.path.abspath(p).replace("\\", "/")


def apply_replace(p, rules):
    for old, new in rules:
        if p.startswith(old):
            return new + p[len(old):]
    return p


def get_duration(path):
    if path.lower().endswith(".wav"):
        try:  # ไม่ต้องติดตั้งอะไรเพิ่ม
            import wave
            with wave.open(path) as w:
                return w.getnframes() / w.getframerate()
        except Exception:
            pass
    try:
        import soundfile as sf
        return sf.info(path).duration
    except Exception:
        pass
    try:  # mp3 กับ soundfile รุ่นเก่า
        import librosa
        return librosa.get_duration(path=path)
    except Exception as e:
        print(f"  [ข้าม] อ่านความยาวไม่ได้: {path} ({e})")
        return None


def read_manifest(path, path_col=None):
    sep = "\t" if path.lower().endswith(".tsv") else ","
    base = os.path.dirname(os.path.abspath(path))
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f, delimiter=sep))
    if not rows:
        sys.exit(f"manifest ว่าง: {path}")
    cols = rows[0].keys()
    pc = path_col or next((c for c in PATH_COLS if c in cols), None)
    if pc is None:
        sys.exit(f"หาคอลัมน์ path ใน {path} ไม่เจอ คอลัมน์ที่มี: {list(cols)} -> ใช้ --path_col ระบุ")
    dc = next((c for c in DUR_COLS if c in cols), None)
    out = []
    for r in rows:
        p = r[pc]
        if not os.path.isabs(p):  # path แบบสัมพัทธ์ ให้อิงจากโฟลเดอร์ของ manifest
            p = os.path.join(base, p)
        d = float(r[dc]) if dc and r.get(dc) not in (None, "") else None
        out.append((norm(p), d))
    print(f"  manifest {os.path.basename(path)}: ใช้คอลัมน์ path='{pc}', duration='{dc}', {len(out)} แถว")
    return out


def read_folder(folder):
    files = sorted(p for p in glob.glob(os.path.join(folder, "**", "*"), recursive=True)
                   if p.lower().endswith(AUDIO_EXT))
    print(f"  โฟลเดอร์ {folder}: เจอไฟล์เสียง {len(files)} ไฟล์")
    return [(norm(p), None) for p in files]


def convert(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if not os.path.exists(dst):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-ac", "1", "-ar", "16000", dst], check=False)
    return dst if os.path.exists(dst) else None


def build_split(name, src, args):
    print(f"[{name}]")
    if not os.path.exists(src):
        sys.exit(f"ไม่เจอ {src}")
    items = read_manifest(src, args.path_col) if os.path.isfile(src) else read_folder(src)
    missing = [p for p, _ in items if not os.path.exists(p)]
    if missing:
        print(f"  [เตือน] หาไฟล์ไม่เจอ {len(missing)} ไฟล์ เช่น {missing[0]} (จะข้ามไฟล์เหล่านี้)")
        items = [(p, d) for p, d in items if os.path.exists(p)]

    if args.convert_to:
        out_dir = os.path.join(args.convert_to, name)
        jobs = [(p, norm(os.path.join(out_dir, os.path.splitext(os.path.basename(p))[0] + ".wav"))) for p, _ in items]
        with ThreadPoolExecutor(args.workers) as ex:
            res = list(ex.map(lambda j: convert(*j), jobs))
        items = [(r, None) for r in res if r]  # ความยาวอาจเปลี่ยนนิดหน่อยหลังแปลง จึงอ่านใหม่
        print(f"  แปลงเป็น wav 16kHz แล้ว {len(items)} ไฟล์ -> {out_dir}")

    with ThreadPoolExecutor(args.workers) as ex:
        durs = list(ex.map(lambda it: it[1] if it[1] is not None else get_duration(it[0]), items))

    kept, too_short, too_long = [], 0, 0
    for (p, _), d in zip(items, durs):
        if d is None:
            continue
        if d < args.min_dur:
            too_short += 1; continue
        if args.max_dur > 0 and d > args.max_dur:
            too_long += 1; continue
        kept.append((p, d))

    spaced = [p for p, _ in kept if " " in apply_replace(p, args.replace)]
    if spaced:
        sys.exit(f"path มีช่องว่าง {len(spaced)} ไฟล์ เช่น '{spaced[0]}' -> FlowSE แยกคอลัมน์ด้วยช่องว่าง "
                 f"ให้ย้าย/เปลี่ยนชื่อโฟลเดอร์ให้ไม่มีช่องว่างก่อน")

    if not kept:
        sys.exit(f"split {name} ไม่เหลือไฟล์เลย ตรวจ path / ความยาวคลิป")
    out = os.path.join(args.out_dir, f"clean_{name}.scp")
    with open(out, "w", encoding="utf-8", newline="\n") as o:
        for p, d in kept:
            o.write(f"{apply_replace(p, args.replace)} {round(d, 3)}\n")
    print(f"  -> {out}: {len(kept)} ไฟล์ (ตัดสั้นกว่า {args.min_dur}s: {too_short}, ยาวกว่า {args.max_dur}s: {too_long})")
    return kept


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True, help="โฟลเดอร์หรือ manifest ของ clean train")
    ap.add_argument("--val", required=True, help="โฟลเดอร์หรือ manifest ของ clean val")
    ap.add_argument("--test", help="โฟลเดอร์หรือ manifest ของ clean test (ไม่ใช้ฝึก แต่เขียนไว้เผื่อวัดผล)")
    ap.add_argument("--noise_dir", required=True, help="โฟลเดอร์ noise (เช่น demand_16k)")
    ap.add_argument("--out_dir", default="datalist/cv10k", help="ที่เก็บ scp (ควรอยู่ใน FlowSE/datalist/...)")
    ap.add_argument("--path_col", help="ชื่อคอลัมน์ path ใน manifest ถ้าหาอัตโนมัติไม่เจอ")
    ap.add_argument("--min_dur", type=float, default=2.0, help="ตัดคลิปสั้นกว่านี้ (ค่าเดิมในโน้ตบุ๊ก 2.0)")
    ap.add_argument("--max_dur", type=float, default=10.0, help="ตัดคลิปยาวกว่านี้ (ค่าเดิม 10.0, ใส่ 0 = ไม่ตัด)")
    ap.add_argument("--convert_to", help="แปลงไฟล์เป็น wav 16kHz mono ไว้ที่โฟลเดอร์นี้ก่อน (ต้องมี ffmpeg)")
    ap.add_argument("--replace", action="append", default=[], metavar="OLD=NEW",
                    help="เปลี่ยน prefix ของ path ในไฟล์ scp เช่น D:/cv10k=/content/cv10k (ใส่ได้หลายครั้ง)")
    ap.add_argument("--test_noisy_manifest", help="manifest ของ noisy test จาก mix_noise.py (มี noisy_path, clean_path)")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    args.replace = [tuple(norm(x) if i == 0 else x for i, x in enumerate(r.split("=", 1))) for r in args.replace]

    os.makedirs(args.out_dir, exist_ok=True)
    splits = {"train": args.train, "val": args.val}
    if args.test:
        splits["test"] = args.test
    kept = {n: build_split(n, s, args) for n, s in splits.items()}

    # ตรวจว่า split ไม่มีไฟล์ซ้ำกัน (เทียบจากชื่อไฟล์)
    names = {n: {os.path.splitext(os.path.basename(p))[0] for p, _ in v} for n, v in kept.items()}
    ks = list(names)
    for i in range(len(ks)):
        for j in range(i + 1, len(ks)):
            dup = names[ks[i]] & names[ks[j]]
            if dup:
                print(f"[เตือน] {ks[i]} กับ {ks[j]} มีคลิปซ้ำกัน {len(dup)} คลิป เช่น {next(iter(dup))}")

    noise = sorted(norm(p) for p in glob.glob(os.path.join(args.noise_dir, "**", "*.wav"), recursive=True))
    noise = [apply_replace(p, args.replace) for p in noise]
    if not noise:
        sys.exit(f"ไม่เจอไฟล์ .wav ใน {args.noise_dir}")
    assert all(" " not in p for p in noise), "path ของ noise มีช่องว่าง"
    with open(os.path.join(args.out_dir, "noise.scp"), "w", encoding="utf-8", newline="\n") as o:
        o.write("\n".join(noise) + "\n")
    with open(os.path.join(args.out_dir, "rir_dummy.scp"), "w", newline="\n") as o:
        o.write("/content/dummy_rir.wav 1.0\n")  # ไม่ถูกเปิดอ่าน เพราะความน่าจะเป็น p3-p6 = 0
    json.dump({}, open(os.path.join(args.out_dir, "text_empty.json"), "w"))
    print(f"[noise] {len(noise)} ไฟล์ -> noise.scp  (+ rir_dummy.scp, text_empty.json)")

    if args.test_noisy_manifest:
        with open(args.test_noisy_manifest, encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        for c in ("noisy_path", "clean_path"):
            if c not in rows[0]:
                sys.exit(f"{args.test_noisy_manifest} ไม่มีคอลัมน์ {c} (มี: {list(rows[0])})")
        dirs = {os.path.dirname(norm(r["noisy_path"])) for r in rows}
        utts = {os.path.splitext(os.path.basename(r["noisy_path"]))[0]: "" for r in rows}
        json.dump(utts, open(os.path.join(args.out_dir, "test_noisy.json"), "w"), ensure_ascii=False)
        with open(os.path.join(args.out_dir, "test_pairs.csv"), "w", encoding="utf-8", newline="") as o:
            w = csv.DictWriter(o, fieldnames=list(rows[0]) + ["utt"])
            w.writeheader()
            for r in rows:
                r = dict(r)
                r["noisy_path"] = apply_replace(norm(r["noisy_path"]), args.replace)
                r["clean_path"] = apply_replace(norm(r["clean_path"]), args.replace)
                r["utt"] = os.path.splitext(os.path.basename(r["noisy_path"]))[0]
                w.writerow(r)
        print(f"[test noisy] {len(utts)} ไฟล์ -> test_noisy.json, test_pairs.csv")
        print(f"  mix_dir สำหรับ infer: {[apply_replace(d, args.replace) for d in dirs]}"
              + ("  [เตือน] noisy อยู่หลายโฟลเดอร์ infer.py อ่านได้ทีละโฟลเดอร์" if len(dirs) > 1 else ""))

    print("เสร็จ ตรวจด้วย: head -2", os.path.join(args.out_dir, "clean_train.scp"))


if __name__ == "__main__":
    main()

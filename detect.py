"""Eksperimen YOLO pretrained: batas pengetahuan model pada buah dan sayur lokal.

Nama kelompok diambil dari nama file dengan membuang angka urutan di akhir.
Contoh: jeruk_lokal2.jpeg -> jeruk_lokal, salak (2).jpg -> salak,
mangga4.jpg -> mangga, kontrol-pisang_01.jpg -> kontrol-pisang.
"""
import argparse
import csv
import glob
import os
import re
from collections import defaultdict

from ultralytics import YOLO

EKSTENSI = (".jpg", ".jpeg", ".png")


def cari_foto(folder):
    daftar = []
    for ext in EKSTENSI:
        daftar += glob.glob(os.path.join(folder, "*" + ext))
    return sorted(daftar)


def nama_kelompok(nama_file):
    dasar = os.path.splitext(os.path.basename(nama_file))[0]
    # buang angka urutan di akhir, misalnya "_01", "2", " (3)"
    bersih = re.sub(r"[\s_]*(\(\d+\)|\d+)$", "", dasar).strip(" _-")
    return bersih if bersih else dasar


def main():
    parser = argparse.ArgumentParser(description="Deteksi objek dengan YOLO pretrained")
    parser.add_argument("--source", default="foto", help="folder foto uji")
    parser.add_argument("--output", default="hasil", help="folder hasil")
    parser.add_argument("--model", default="yolo11n.pt", help="bobot model, mis. yolo11n.pt atau yolo11s.pt")
    parser.add_argument("--conf", type=float, default=0.25, help="confidence threshold")
    args = parser.parse_args()

    foto = cari_foto(args.source)
    if not foto:
        raise SystemExit(f"Tidak ada foto di folder '{args.source}'")

    os.makedirs(args.output, exist_ok=True)
    model = YOLO(args.model)

    detail = []  # satu baris per objek terdeteksi
    jumlah_foto = defaultdict(int)
    foto_kosong = defaultdict(int)
    kumpulan = defaultdict(list)  # (kelompok, label) -> daftar confidence

    for path in foto:
        kelompok = nama_kelompok(path)
        jumlah_foto[kelompok] += 1

        hasil = model(path, conf=args.conf)[0]
        hasil.save(filename=os.path.join(args.output, os.path.basename(path)))

        if len(hasil.boxes) == 0:
            foto_kosong[kelompok] += 1
            print(f"{os.path.basename(path)}: tidak ada deteksi")
            continue

        for box in hasil.boxes:
            label = model.names[int(box.cls)]
            conf = round(float(box.conf), 2)
            detail.append([os.path.basename(path), kelompok, label, conf])
            kumpulan[(kelompok, label)].append(conf)
            print(f"{os.path.basename(path)}: {label} {conf}")

    # CSV detail: semua deteksi
    with open(os.path.join(args.output, "detail.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "kelompok", "label", "confidence"])
        w.writerows(detail)

    # CSV ringkasan: bahan untuk tabel di jurnal
    with open(os.path.join(args.output, "ringkasan.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["kelompok", "jumlah_foto", "foto_tanpa_deteksi", "label", "jumlah_deteksi", "rata_rata_confidence"])
        for kelompok in sorted(jumlah_foto):
            labels = sorted(l for (k, l) in kumpulan if k == kelompok)
            if not labels:
                w.writerow([kelompok, jumlah_foto[kelompok], foto_kosong[kelompok], "-", 0, ""])
            for label in labels:
                nilai = kumpulan[(kelompok, label)]
                w.writerow([
                    kelompok, jumlah_foto[kelompok], foto_kosong[kelompok],
                    label, len(nilai), round(sum(nilai) / len(nilai), 2),
                ])

    print(f"\nSelesai. {len(foto)} foto diproses (conf={args.conf}).")
    print(f"Gambar anotasi, detail.csv, dan ringkasan.csv ada di folder '{args.output}'.")


if __name__ == "__main__":
    main()
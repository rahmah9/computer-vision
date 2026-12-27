# Eksperimen YOLO: Batas Pengetahuan Model pada Buah dan Sayur Lokal

Tugas akhir Computer Vision, Studi Kasus 5.

**Pertanyaan eksperimen:** apa yang terjadi jika model YOLO pretrained (kelas COCO) diberi buah lokal yang tidak ada di COCO, yaitu rambutan, salak, mangga, jeruk lokal, dan kelengkeng?

Model yang dipakai adalah YOLO pretrained (`yolo11n.pt`) tanpa training ulang.

## Sumber foto

Foto dibagi dua folder agar jelas mana foto sendiri dan mana yang bukan:

| Folder | Isi | Jumlah |
|---|---|---|
| `foto/` | Foto sendiri: apel, jeruk, jeruk lokal, mangga, pisang, wortel | 15 |
| `foto_luar/` | Foto dari internet (bukan foto sendiri): apel, brokoli, jeruk, jeruk lokal, kelengkeng, mangga, rambutan, salak, wortel | 22 |

Sumber setiap foto di `foto_luar/` dicatat di `foto_luar/sumber_foto.csv`.
Rambutan, salak, kelengkeng, dan brokoli hanya memakai foto dari internet.

## Instalasi

Butuh Python 3.9 atau lebih baru.

```bash
pip install -r requirements.txt
```

(Opsional) pakai virtual environment:

```bash
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Linux/Mac
```

Di Windows, jika perintah `python` tidak dikenali, gunakan `py`.

## Cara menjalankan

```bash
python detect.py --source foto --output hasil_sendiri
python detect.py --source foto_luar --output hasil_luar
```

Opsi:

| Argumen | Default | Keterangan |
|---|---|---|
| `--source` | `foto` | folder foto uji |
| `--output` | `hasil` | folder hasil |
| `--model` | `yolo11n.pt` | bobot model (mis. `yolo11s.pt`) |
| `--conf` | `0.25` | confidence threshold |

Contoh dengan threshold lebih rendah:

```bash
python detect.py --source foto --output hasil_sendiri_conf01 --conf 0.1
```

Nama kelompok di tabel diambil dari nama file dengan membuang angka urutan di akhir.
Contoh: `jeruk_lokal2.jpeg` menjadi kelompok `jeruk_lokal`, `salak (2).jpeg` menjadi `salak`.

## Fitur

- Deteksi seluruh foto dalam satu folder (batch processing)
- Confidence threshold bisa diatur lewat argumen `--conf`
- Export hasil ke CSV (`detail.csv` dan `ringkasan.csv`)
- Gambar hasil anotasi tersimpan otomatis

## Hasil ringkas (conf 0.25)

| Buah | Sumber | Label yang paling sering muncul |
|---|---|---|
| Rambutan | internet | tidak ada deteksi |
| Salak | internet | vase, apple, sports ball |
| Mangga | sendiri + internet | apple |
| Kelengkeng | internet | orange, apple, donut |
| Jeruk lokal | sendiri + internet | orange, apple |

Analisis lengkap ada di jurnal (`jurnal.pdf`).

## Keterbatasan

- 22 dari 37 foto bukan foto sendiri.
- Jumlah foto per buah kecil (1 sampai 4).
- Perbedaan sumber dan latar foto membuat perbandingan antar kelompok tidak sepenuhnya adil.

## Struktur

```
detect.py            skrip utama
requirements.txt     dependensi
foto/                foto sendiri
foto_luar/           foto dari internet + sumber_foto.csv
hasil_sendiri/       hasil deteksi foto sendiri
hasil_luar/          hasil deteksi foto internet
jurnal.pdf           scan jurnal eksperimen
```

## Video presentasi

https://youtu.be/hqQWmc6dpk0
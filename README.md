# AI Hand Blur Camera

Aplikasi webcam real-time: saat tangan terangkat di atas bahu, tampilan kamera otomatis menjadi blur.

## Fitur

- Buka kamera/webcam secara real-time
- Deteksi pose tubuh dengan MediaPipe
- Trigger blur saat tangan kiri atau kanan terangkat
- Preview mirror seperti kamera selfie
- Overlay status, FPS, dan pose landmarks

## Install

```bash
pip install -r requirements.txt
```

## Jalankan

```bash
python main.py
```

Kalau memakai virtual environment project ini:

```bash
.\.venv\Scripts\python.exe main.py
```

## Opsi

```bash
python main.py --camera 0
python main.py --camera 1
python main.py --blur 101
python main.py --width 1280 --height 720
python main.py --no-mirror
python main.py --no-landmarks
```

## Cara Pakai

1. Jalankan aplikasi.
2. Pastikan badan bagian atas terlihat kamera.
3. Angkat tangan kiri atau kanan di atas bahu.
4. Kamera akan blur selama tangan masih terangkat.
5. Tekan `Q` atau `ESC` untuk keluar.

## Catatan

File model pose disimpan di `models/pose_landmarker_lite.task`.
Saat pertama kali jalan, MediaPipe bisa butuh beberapa detik untuk memuat model.
Log seperti `TensorFlow Lite XNNPACK delegate` dan `inference_feedback_manager`
normal dari MediaPipe, bukan error aplikasi.
Kalau kamera tidak terbuka, coba ganti `--camera 1`.
Kalau MediaPipe belum terinstall, jalankan ulang `pip install -r requirements.txt`.

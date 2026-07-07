import argparse
import os
import time

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from config.settings import BLUR_KERNEL
from config.settings import CAMERA_INDEX
from config.settings import DRAW_LANDMARKS
from config.settings import FRAME_HEIGHT
from config.settings import FRAME_WIDTH
from config.settings import HAND_RAISE_MARGIN
from config.settings import MIRROR_PREVIEW
from config.settings import WINDOW_NAME


def parse_args():
    parser = argparse.ArgumentParser(
        description="Blur webcam secara real-time saat tangan terangkat."
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=CAMERA_INDEX,
        help="Index webcam yang dipakai."
    )
    parser.add_argument(
        "--width",
        type=int,
        default=FRAME_WIDTH,
        help="Lebar frame kamera."
    )
    parser.add_argument(
        "--height",
        type=int,
        default=FRAME_HEIGHT,
        help="Tinggi frame kamera."
    )
    parser.add_argument(
        "--blur",
        type=int,
        default=BLUR_KERNEL,
        help="Kekuatan blur. Angka genap otomatis dibuat ganjil."
    )
    parser.add_argument(
        "--margin",
        type=float,
        default=HAND_RAISE_MARGIN,
        help="Jarak minimal wrist di atas shoulder untuk trigger blur."
    )
    parser.add_argument(
        "--no-mirror",
        action="store_true",
        help="Matikan mirror preview."
    )
    parser.add_argument(
        "--no-landmarks",
        action="store_true",
        help="Sembunyikan garis pose/landmark."
    )

    return parser.parse_args()


def draw_overlay(cv2, frame, hand_raised, fps):
    status = "BLUR ON - HAND RAISED" if hand_raised else "NORMAL - RAISE HAND"
    color = (0, 255, 0) if hand_raised else (0, 220, 255)

    cv2.rectangle(
        frame,
        (0, 0),
        (frame.shape[1], 74),
        (0, 0, 0),
        -1
    )
    cv2.putText(
        frame,
        status,
        (24, 44),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        color,
        2,
        cv2.LINE_AA
    )
    cv2.putText(
        frame,
        f"FPS: {fps:.1f} | Q/ESC: keluar",
        (24, frame.shape[0] - 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )


def run_camera(args):
    try:
        import cv2

        from effects.blur import apply_blur
        from utils.camera import open_camera
        from utils.pose import HandRaiseDetector
    except ImportError as exc:
        raise RuntimeError(
            "Dependency belum lengkap. Jalankan: pip install -r requirements.txt"
        ) from exc

    cap = None
    detector = None
    mirror_preview = MIRROR_PREVIEW and not args.no_mirror
    last_time = time.perf_counter()
    fps = 0.0

    try:
        print("Membuka kamera...", flush=True)
        cap = open_camera(
            args.camera,
            args.width,
            args.height
        )

        print("Memuat model pose MediaPipe...", flush=True)
        print("Tunggu sebentar, proses pertama bisa beberapa detik.", flush=True)
        detector = HandRaiseDetector(
            margin=args.margin,
            draw_landmarks=DRAW_LANDMARKS and not args.no_landmarks
        )

        print("Model pose siap.", flush=True)
        print("Kamera aktif.")
        print("Angkat tangan di atas bahu untuk mengaktifkan blur.")
        print("Tekan Q atau ESC untuk keluar.")

        while True:
            ok, frame = cap.read()

            if not ok:
                raise RuntimeError("Gagal membaca frame dari kamera.")

            if mirror_preview:
                frame = cv2.flip(frame, 1)

            hand_raised, results = detector.process(frame)

            if hand_raised:
                output = apply_blur(
                    frame,
                    args.blur
                )
            else:
                output = frame.copy()

            detector.draw(output, results)

            now = time.perf_counter()
            elapsed = max(0.0001, now - last_time)
            fps = (fps * 0.9) + ((1.0 / elapsed) * 0.1)
            last_time = now

            draw_overlay(
                cv2,
                output,
                hand_raised,
                fps
            )

            cv2.imshow(WINDOW_NAME, output)
            key = cv2.waitKey(1) & 0xFF

            if key in (27, ord("q")):
                break
    finally:
        if detector is not None:
            detector.close()

        if cap is not None:
            cap.release()

        cv2.destroyAllWindows()


def main():
    args = parse_args()

    try:
        run_camera(args)
    except KeyboardInterrupt:
        print("\nProgram dihentikan.")
        return 130
    except RuntimeError as exc:
        print(f"Error: {exc}")
        return 1
    except Exception as exc:
        print(f"Error tidak terduga: {exc}")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

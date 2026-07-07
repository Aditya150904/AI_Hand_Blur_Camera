import cv2


def open_camera(index, width, height):
    cap = cv2.VideoCapture(index)

    if not cap.isOpened():
        raise RuntimeError(
            f"Kamera index {index} tidak bisa dibuka. "
            "Coba ganti --camera 1 atau cek izin kamera."
        )

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    return cap

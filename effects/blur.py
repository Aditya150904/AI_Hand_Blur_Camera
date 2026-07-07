import cv2

from config.settings import BLUR_KERNEL


def make_odd_kernel(value):
    value = max(1, int(round(value)))

    if value % 2 == 0:
        value += 1

    return value


def apply_blur(image, kernel_size=BLUR_KERNEL):
    kernel_size = make_odd_kernel(kernel_size)

    return cv2.GaussianBlur(
        image,
        (kernel_size, kernel_size),
        0
    )

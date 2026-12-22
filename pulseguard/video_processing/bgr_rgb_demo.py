"""Demonstrate the difference between OpenCV's BGR and RGB channel order.

OpenCV stores a colour image as a NumPy array whose last axis holds the
three colour channels in **BGR** order:

    pixel = [Blue, Green, Red]

Most other image tools (and humans writing "RGB") use **RGB** order:

    pixel = [Red, Green, Blue]

The same physical colour has different numbers in different positions
depending on the order. Green is in the middle in both orders, so it does
not move; only the Blue and Red ends swap places.

This script needs no video file and opens no window. It creates a tiny
synthetic image, converts it from BGR to RGB with OpenCV, prints the
sample pixel before and after, and verifies the conversion with
assertions.

Run it from the terminal with either of:

    python -m pulseguard.video_processing.bgr_rgb_demo
    python pulseguard/video_processing/bgr_rgb_demo.py

Expected sample pixel:

    BGR pixel: [30, 20, 10]   # Blue=30, Green=20, Red=10
    RGB pixel: [10, 20, 30]   # Red=10, Green=20, Blue=30
"""

import cv2
import numpy as np

# One sample colour, written in OpenCV's BGR order.
# BGR = [Blue=30, Green=20, Red=10]
SAMPLE_BGR = (30, 20, 10)

# The same colour, written in RGB order.
# RGB = [Red=10, Green=20, Blue=30]
# Notice that the values are reversed: only the ends (Blue/Red) swap.
SAMPLE_RGB = (10, 20, 30)


def create_synthetic_bgr_image() -> np.ndarray:
    """Create a tiny 2x2 image filled with the sample pixel (BGR order).

    Returns:
        Array of shape ``(2, 2, 3)`` and dtype ``uint8``. The shape is
        ``(height, width, channels)`` — 2 rows, 2 columns, 3 channels.
    """
    image = np.zeros((2, 2, 3), dtype=np.uint8)
    # Every pixel gets [Blue, Green, Red] = [30, 20, 10].
    image[:, :] = SAMPLE_BGR
    return image


def main() -> None:
    """Create a synthetic BGR image, convert it to RGB, and verify it."""
    # 1. Create a small synthetic image in BGR order (no video needed).
    bgr_image = create_synthetic_bgr_image()
    print(f"Synthetic BGR image shape (height, width, channels): {bgr_image.shape}")
    print(f"Synthetic BGR image dtype: {bgr_image.dtype}")

    # 2. Extract one sample pixel: image[row, column], so [0, 0] is the
    #    top-left pixel. Its three values are the channel values.
    bgr_pixel = bgr_image[0, 0]
    print("\n--- Before conversion (OpenCV BGR order) ---")
    print(f"BGR pixel: {bgr_pixel.tolist()}")  # e.g. [30, 20, 10]
    print(f"  Blue={int(bgr_pixel[0])}, Green={int(bgr_pixel[1])}, Red={int(bgr_pixel[2])}")

    # 3. Convert the whole image from BGR to RGB using OpenCV.
    #    cv2.COLOR_BGR2RGB tells OpenCV: "the input is BGR, reorder to RGB".
    rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)

    # 4. Extract the same sample pixel from the converted image.
    rgb_pixel = rgb_image[0, 0]
    print("\n--- After conversion (RGB order) ---")
    print(f"RGB pixel: {rgb_pixel.tolist()}")  # e.g. [10, 20, 30]
    print(f"  Red={int(rgb_pixel[0])}, Green={int(rgb_pixel[1])}, Blue={int(rgb_pixel[2])}")

    # 5. Explain the channel order.
    print("\n--- Why did the numbers change position? ---")
    print("OpenCV orders channels as BGR: [Blue, Green, Red]  -> [30, 20, 10]")
    print("RGB orders channels as RGB:    [Red, Green, Blue]  -> [10, 20, 30]")
    print("It is the same colour. Green (20) stays in the middle;")
    print("the Blue and Red values swap ends because the order is reversed.")

    # 6. Verify the conversion with assertions. If any of these fail,
    #    Python raises AssertionError and the script stops with an error.
    assert bgr_image.shape == (2, 2, 3), "BGR image should be 2x2 with 3 channels"
    assert bgr_image.dtype == np.uint8, "BGR image should have dtype uint8"
    assert tuple(int(v) for v in bgr_pixel) == SAMPLE_BGR == (30, 20, 10)
    assert rgb_image.shape == bgr_image.shape, "Conversion must not change the shape"
    assert rgb_image.dtype == np.uint8, "Conversion must not change the dtype"
    assert tuple(int(v) for v in rgb_pixel) == SAMPLE_RGB == (10, 20, 30)
    # Green is the middle channel in both orders, so it must be unchanged.
    assert rgb_pixel[1] == bgr_pixel[1] == 20
    # Red and Blue swap ends.
    assert rgb_pixel[0] == bgr_pixel[2] == 10  # Red
    assert rgb_pixel[2] == bgr_pixel[0] == 30  # Blue
    # Converting back from RGB to BGR restores the original image.
    restored_bgr = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
    assert np.array_equal(restored_bgr, bgr_image), "RGB -> BGR should restore the original"

    print("\nAll assertions passed: BGR [30, 20, 10] correctly converted to RGB [10, 20, 30].")


if __name__ == "__main__":
    main()

import cv2
import numpy as np
import pytest

from config import TEST_IMAGE_PATH, MAX_SIDE
from s2c.preprocess import (
    estimate_skew, deskew, to_gray, binarize, find_symbols,
    split_wires, crop_symbol, merge_boxes, load_image, preprocess,
)

def create_canvas():
    """White 600x800 grayscale image."""
    return np.full((600, 800), 255, dtype=np.uint8)

def rotate_image(image, angle):
    """Rotate around the center (positive angle = counter-clockwise)."""
    h, w = image.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(image, M, (w, h), borderValue=255)

def create_straight_lines():
    image = create_canvas()
    cv2.line(image, (100, 200), (700, 200), 0, 3)
    cv2.line(image, (400, 100), (400, 500), 0, 3)
    return image

def create_two_symbols_image():
    """Two thick zigzags joined by a thin 3 px wire."""
    image = create_canvas()
    left = np.array([[100, 250], [130, 200], [160, 300], [190, 200], [220, 250]], np.int32)
    right = np.array([[580, 250], [610, 200], [640, 300], [670, 200], [700, 250]], np.int32)
    cv2.polylines(image, [left], False, 0, 18)
    cv2.polylines(image, [right], False, 0, 18)
    cv2.line(image, (220, 250), (580, 250), 0, 3)
    return image

def test_load_image_missing_file_raises_error():
    with pytest.raises(FileNotFoundError):
        load_image("nope.png")

def test_to_gray_resizes_keeping_aspect_ratio():
    big = np.full((900, 2400, 3), 255, np.uint8)       # H=900, W=2400
    gray = to_gray(big)
    assert gray.ndim == 2
    assert gray.shape == (450, 1200)                   # longest side = MAX_SIDE, ratio kept
    assert max(gray.shape) == MAX_SIDE

def test_to_gray_portrait_image_not_transposed():
    tall = np.full((2400, 900, 3), 255, np.uint8)      # H=2400, W=900
    assert to_gray(tall).shape == (1200, 450)          # catches the (h, w) vs (w, h) bug

def test_clean_image_has_zero_skew():
    assert abs(estimate_skew(create_straight_lines())) < 0.5

@pytest.mark.parametrize("rot", [5, -5])
def test_skew_sign_and_deskew(rot):
    image = rotate_image(create_straight_lines(), rot)
    angle = estimate_skew(image)
    assert abs(angle - (-rot)) <= 0.5                  # detected angle = correction to apply
    corrected = deskew(image, angle)
    assert abs(estimate_skew(corrected)) < 0.5

def test_deskew_keeps_shape_and_white_border():
    image = create_straight_lines()
    out = deskew(image, 5)
    assert out.shape == image.shape
    assert out[0, 0] == 255                            # border is white, not black

def test_binarize_handles_gradient_shadow():
    height, width = 600, 800
    gradient = np.tile(np.linspace(170, 255, width, dtype=np.uint8), (height, 1))
    cv2.line(gradient, (100, 150), (700, 150), 0, 3)
    cv2.line(gradient, (200, 300), (600, 400), 0, 3)
    cv2.rectangle(gradient, (300, 200), (450, 350), 0, 3)

    binary = binarize(gradient)

    assert np.count_nonzero(binary[145:156, 100:700]) > 100       # pen strokes found
    empty = binary[450:550, 100:700]
    assert np.count_nonzero(empty) / empty.size < 0.05            # shadow is not ink

def test_find_symbols_detects_two_symbols_in_order():
    symbols = find_symbols(binarize(create_two_symbols_image()))
    assert len(symbols) == 2
    assert symbols[0]["id"] == 0 and symbols[1]["id"] == 1
    assert symbols[0]["bbox"][0] < symbols[1]["bbox"][0]          # left one first

def test_split_wires_removes_ink_inside_symbol_boxes():
    binary = binarize(create_two_symbols_image())
    symbols = find_symbols(binary)
    wire_mask = split_wires(binary, symbols)

    for s in symbols:
        x, y, w, h = s["bbox"]
        assert np.count_nonzero(wire_mask[y:y + h, x:x + w]) == 0

    # the connecting wire must survive between the boxes
    x0, _, w0, _ = symbols[0]["bbox"]
    x1 = symbols[1]["bbox"][0]
    mid = (x0 + w0 + x1) // 2
    assert np.count_nonzero(wire_mask[248:253, mid - 5:mid + 5]) > 0

def test_split_wires_does_not_modify_input():
    binary = binarize(create_two_symbols_image())
    before = binary.copy()
    split_wires(binary, find_symbols(binary))
    assert np.array_equal(binary, before)

def test_symbol_crops_have_expected_format():
    binary = binarize(create_two_symbols_image())
    for s in find_symbols(binary):
        crop = crop_symbol(binary, s["bbox"])
        assert crop.shape == (224, 224)
        assert crop.dtype == np.uint8
        assert np.count_nonzero(crop == 255) / crop.size > 0.50   # mostly white background
        assert np.count_nonzero(crop < 128) > 0                   # but the ink is there

def test_preprocess_synthetic_end_to_end(tmp_path):
    path = tmp_path / "two.png"
    cv2.imwrite(str(path), create_two_symbols_image())

    res = preprocess(path)

    assert len(res.symbols) == 2
    assert [s.id for s in res.symbols] == [0, 1]
    assert res.symbols[0].bbox[0] < res.symbols[1].bbox[0]
    assert abs(res.skew_deg) < 0.5
    assert res.binary.shape == res.wire_mask.shape == res.gray.shape
    for s in res.symbols:
        assert s.crop.shape == (224, 224) and s.crop.dtype == np.uint8


def test_preprocess_writes_debug_images(tmp_path):
    path = tmp_path / "two.png"
    cv2.imwrite(str(path), create_two_symbols_image())
    preprocess(path, debug_dir=tmp_path / "dbg")
    for name in ("binary.png", "wire_mask.png", "overlay.png"):
        assert (tmp_path / "dbg" / name).exists()

def test_merge_boxes_unions_touching_and_keeps_far_apart():
    merged = merge_boxes([(0, 0, 10, 10), (12, 0, 10, 10), (100, 100, 10, 10)], gap=5)
    assert sorted(merged) == [(0, 0, 22, 10), (100, 100, 10, 10)]

def test_merge_boxes_chains_three_fragments():
    assert merge_boxes([(0, 0, 10, 10), (12, 0, 10, 10), (24, 0, 10, 10)], gap=5) == [(0, 0, 34, 10)]

@pytest.mark.skipif(not TEST_IMAGE_PATH.exists(),
                    reason=f"Test image not found: {TEST_IMAGE_PATH}")
def test_real_image_pipeline():
    res = preprocess(TEST_IMAGE_PATH, debug_dir="results/debug")

    assert res.wire_mask.shape == res.binary.shape
    for s in res.symbols:
        assert s.crop.shape == (224, 224) and s.crop.dtype == np.uint8

    print(f"\nDetected symbols: {len(res.symbols)}")
    print(f"Estimated skew: {res.skew_deg:.2f} degrees")
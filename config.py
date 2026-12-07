
from pathlib import Path

from pathlib import Path
BLUR_KSIZE = 5
TEST_IMAGE_PATH = Path(__file__).parent / "data" / "sketches" / "test_01.png"

MAX_SIDE = 1200          # resize so the longest side = 1200 px (params then scale-independent)
BLUR_KSIZE = 5           # Gaussian blur, odd
THRESH_WINDOW = 31       # w in eq. (1), must be odd
THRESH_C = 25            # C in eq. (1) was : 10
SKEW_MAX_DEG = 15        # ignore |angle| above this (probably not skew)
DENSITY_WIN = 31         # window for local ink density
DENSITY_THR = 0.30       # above = symbol, below = wire
SYMBOL_PAD = 15        # dilation so the bbox covers the whole symbol
MIN_SYMBOL_AREA = 600    # px, removes junction dots and noise
CROP_SIZE = 224
CROP_MARGIN = 6
BORDER_MARGIN = 10     # ignore detections touching the image border
MERGE_GAP = 10          # boxes closer than this are the same symbol
BOX_PAD = 10            # grow each final box so the stroke ends are inside
MIN_SYMBOL_SIDE = 60    # a symbol's longest side must be at least this; kills corners
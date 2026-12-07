
from pathlib import Path

from pathlib import Path
BLUR_KSIZE = 5
TEST_IMAGE_PATH = Path(__file__).parent / "data" / "sketches" / "test_01.png"

MAX_SIDE = 1200          # resize so the longest side = 1200 px (params then scale-independent)
BLUR_KSIZE = 5           # Gaussian blur, odd
THRESH_WINDOW = 31       # w in eq. (1), must be odd
THRESH_C = 10            # C in eq. (1)
SKEW_MAX_DEG = 15        # ignore |angle| above this (probably not skew)
DENSITY_WIN = 31         # window for local ink density
DENSITY_THR = 0.5       # above = symbol, below = wire
SYMBOL_PAD = 15        # dilation so the bbox covers the whole symbol
MIN_SYMBOL_AREA = 600    # px, removes junction dots and noise
CROP_SIZE = 224
CROP_MARGIN = 6
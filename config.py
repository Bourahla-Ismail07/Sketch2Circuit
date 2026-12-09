from pathlib import Path

ROOT = Path(__file__).parent

# paths :
TEST_IMAGE_PATH = ROOT / "data" / "sketches" / "test_01.png"
DATASETS_PATH = ROOT / "data" / "symbols"
MODELS_DIR = ROOT / "models"

def weights_path(kind):
    return MODELS_DIR / f"{kind}.pt"      # same file name that fit() saves

# preprocessing.py config variables :
MAX_SIDE = 1200          # resize so the longest side = 1200 px (params then scale-independent)
BLUR_KSIZE = 5           # Gaussian blur, odd
THRESH_WINDOW = 31       # w in eq. (1), must be odd
THRESH_C = 25            # C in eq. (1), was 10
SKEW_MAX_DEG = 15        # ignore |angle| above this (probably not skew)
DENSITY_WIN = 31         # window for local ink density
DENSITY_THR = 0.30       # above = symbol, below = wire
SYMBOL_PAD = 15          # dilation so the bbox covers the whole symbol
MIN_SYMBOL_AREA = 600    # px, removes junction dots and noise
CROP_SIZE = 224
CROP_MARGIN = 6
BORDER_MARGIN = 10       # ignore detections touching the image border
MERGE_GAP = 10           # boxes closer than this are the same symbol
BOX_PAD = 10             # grow each final box so the stroke ends are inside
MIN_SYMBOL_SIDE = 60     # a symbol's longest side must be at least this; kills corners

# cnn.py config variables :
CLASSES = ["battery", "capacitor", "diode", "ground", "inductor", "led", "resistor"]   # alphabetical = ImageFolder order
NUM_CLASSES = len(CLASSES)
IMG_MEAN = (0.485, 0.456, 0.406)    # ImageNet, because ResNet18 was pretrained on it
IMG_STD = (0.229, 0.224, 0.225)
BATCH_SIZE = 32
EPOCHS = 15
LR = 1e-3
SEED = 42
TOPK = 3
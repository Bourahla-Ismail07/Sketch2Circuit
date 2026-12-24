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
GROW_GAP = 30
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

# graph.py :
SKELETON_MIN_PIXELS = 25     # wire pieces smaller than this are noise
ATTACH_DIST = 10             # px: a wire this close to a symbol box is attached to it
ENDPOINT_DIR_RADIUS = 15     # px of skeleton used to estimate a loose end's direction
GAP_DMAX = 50                # d_max in eq. (4): loose ends further apart are never joined
GAP_BETA = 30.0              # beta in eq. (4): px of cost per radian of misalignment


# optimize.py :
BEAM_WIDTH = 50              # partial answers kept per step; exact when 3**n_symbols <= BEAM_WIDTH
TOP_K_CIRCUITS = 3           # circuits shown to the user
LAMBDA = 1.0                 # lambda in eq. (5)
PENALTY_WEIGHTS = {          # cost of one violation, in log-probability units
    "no_ground": 6.0,
    "no_source": 6.0,
    "shorted_source": 8.0,
    "floating_net": 3.0,
    "bad_terminal_count": 4.0,
    "diode_no_resistor": 2.0,
}
TEMPERATURE = 1.650000000000001            # fitted on val (see below)
PROB_FLOOR = 1e-4            # avoids log(0)


# llm.py :
LLM_MODEL = "qwen3:4b"
LLM_TEMPERATURE = 0.0
LLM_SEED = 42
LLM_MAX_RETRIES = 2
LLM_TIMEOUT = 300
VALUE_TOL = 1e-9
LED_MODEL = ".model LED D(IS=1e-18 N=1.8 RS=5)"
DIODE_MODEL = ".model DMOD D(IS=1e-14 N=1.0)"

# sim.py :
NGSPICE_PATH = r"C:\Spice64\bin\ngspice_con.exe"
NGSPICE_TIMEOUT = 20
VOLTAGE_TOL = 0.01
VOLTAGE_ABS_TOL = 1e-6
DIODE_IS = 1e-14
DIODE_N = 1.0
LED_IS = 1e-18
LED_N = 1.8
LED_RS = 5.0
GMIN = 1e-12
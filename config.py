import numpy as np
from typing import Dict, List, Tuple

# --- Audio Engine Configuration ---
TARGET_SR: int = 44100
HOP_LENGTH: int = 512
N_FFT: int = 2048
TEMP_DIR_NAME: str = "temp_audio"
EPSILON: float = 1e-6

# --- Simulation Environment ---
DEFAULT_ROOM_X: float = 12.0  # Feet
DEFAULT_ROOM_Y: float = 9.0   # Feet
SPEED_OF_SOUND_FT_S: float = 1125.0
INCREMENT_FT: float = 0.25    # Speaker movement increment
WALL_ABSORPTION: float = 0.1  # Damping factor at walls (0=reflection, 1=absorption)
FDTD_COURANT_NUMBER: float = 0.5 
FDTD_SOURCE_AMPLITUDE_SCALAR: float = 75.0 
FDTD_LIVE_VIEW_NORMALIZATION: float = 5.0
FDTD_MEDIUM_DAMPING: float = 0.0005 

# --- Speaker & Channel Configuration ---
# Positions are in feet relative to room center [0, 0]
SPEAKER_POSITIONS: Dict[str, List[float]] = {
    'L': [-4.0, 4.2], 'R': [4.0, 4.2], 'C': [0.0, 4.2],
    'SUB': [-1.8, -1.8], 'RL': [-4.0, -4.2], 'RR': [4.0, -4.2]
}
SPEAKER_ORDER: List[str] = ['L', 'R', 'C', 'SUB', 'RL', 'RR']
CHANNEL_MAP: Dict[str, int] = {name: i for i, name in enumerate(SPEAKER_ORDER)}
MAX_SPEAKERS: int = len(SPEAKER_ORDER)

# --- Live Preview ---
DEFAULT_GRID_RESOLUTION: int = 100
RESOLUTION_STEPS: List[int] = [
    50, 75, 100, 125, 150, 175, 200, 225, 250, 275, 300, 350, 400, 450, 500, 
    550, 600, 650, 700, 750, 800, 900, 1024, 1280, 1440, 1600, 1920, 2048, 
    2560, 3072, 3840, 4096, 5120, 6144, 7680
]

# --- Audio Frequency Range ---
MIN_FREQ_HZ: float = 20.0
MAX_FREQ_HZ: float = 20000.0
LOG_MIN_FREQ: float = float(np.log(MIN_FREQ_HZ))
LOG_MAX_FREQ: float = float(np.log(MAX_FREQ_HZ))

# --- Video Export ---
EXPORT_VIDEO_FRAMERATE: int = 60

# --- UI Layout ---
UI_PADDING: int = 15
STATUS_BAR_HEIGHT: int = 30
CONTROL_PANEL_HEIGHT: int = 60
SIDE_PANEL_WIDTH: int = 220
LAYERS_PANEL_WIDTH: int = 200
TOOLS_PANEL_HEIGHT: int = 80

# --- UI Color Palette ---
COLOR_BACKGROUND: Tuple[int, int, int] = (25, 28, 32)
COLOR_UI_BG: Tuple[int, int, int] = (40, 44, 52)
COLOR_UI_BG_DARK: Tuple[int, int, int] = (30, 33, 40)
COLOR_BORDER: Tuple[int, int, int] = (60, 66, 78)
COLOR_TEXT: Tuple[int, int, int] = (200, 200, 210)
COLOR_ACCENT: Tuple[int, int, int] = (97, 175, 239)
COLOR_ACCENT_HOVER: Tuple[int, int, int] = (120, 190, 255)
COLOR_WARN: Tuple[int, int, int] = (220, 80, 80)
COLOR_WARN_HOVER: Tuple[int, int, int] = (240, 100, 100)
COLOR_GO: Tuple[int, int, int] = (80, 200, 80)
COLOR_DISABLED: Tuple[int, int, int] = (80, 80, 80)
COLOR_TOOL: Tuple[int, int, int] = (255, 193, 7)
COLOR_TAB_ACTIVE: Tuple[int, int, int] = COLOR_UI_BG
COLOR_TAB_INACTIVE: Tuple[int, int, int] = COLOR_UI_BG_DARK
COLOR_PROBE: Tuple[int, int, int] = (50, 255, 255)
COLOR_GRID: Tuple[int, int, int] = (70, 77, 91)
COLOR_SIM_GRID: Tuple[int, int, int] = (50, 55, 65)

# --- Color Gradient Presets ---
# Type alias for gradient stops: List[Tuple[frequency, Tuple[r, g, b]]]
GradientType = List[Tuple[float, Tuple[int, int, int]]]

GOBSMACKED_GRADIENT: GradientType = [
    (MIN_FREQ_HZ, (10, 0, 130)), (50, (50, 0, 150)), (80, (100, 0, 200)),
    (120, (150, 0, 255)), (160, (0, 50, 255)), (200, (0, 100, 255)),
    (280, (0, 150, 255)), (400, (0, 200, 200)), (600, (0, 255, 150)),
    (800, (0, 255, 100)), (1000, (0, 255, 0)), (1500, (50, 255, 0)),
    (2500, (150, 255, 0)), (3500, (255, 255, 0)), (5000, (255, 200, 0)),
    (7000, (255, 150, 0)), (9000, (255, 100, 0)), (12000, (255, 50, 0)),
    (15000, (255, 0, 0)), (18000, (255, 0, 100)), (MAX_FREQ_HZ, (255, 0, 200)),
]

ANALYSIS_GRADIENT_SCIENTIFIC: GradientType = [
    (MIN_FREQ_HZ, (68, 1, 84)), (100, (59, 82, 139)), (500, (33, 145, 140)),
    (2000, (94, 201, 98)), (10000, (253, 231, 37)), (MAX_FREQ_HZ, (255, 255, 255)),
]

WIDE_GRADIENT_INFERNO: GradientType = [
    (MIN_FREQ_HZ, (0, 0, 4)), (60, (40, 12, 81)), (120, (100, 22, 98)),
    (250, (158, 30, 81)), (500, (212, 59, 41)), (1000, (248, 109, 2)),
    (2500, (252, 183, 50)), (7000, (252, 246, 164)), (MAX_FREQ_HZ, (255, 255, 255)),
]

NEON_GRADIENT_CYBERPUNK: GradientType = [
    (MIN_FREQ_HZ, (13, 13, 43)), (80, (116, 32, 225)), (200, (255, 12, 172)),
    (800, (255, 136, 0)), (3000, (0, 255, 255)), (15000, (191, 255, 0)),
    (MAX_FREQ_HZ, (250, 250, 250)),
]

ANALYSIS_GRADIENT_GRAYSCALE: GradientType = [ 
    (MIN_FREQ_HZ, (0, 0, 0)), (MAX_FREQ_HZ, (255, 255, 255)), 
]

HARMONIC_FIFTHS: GradientType = [
    (MIN_FREQ_HZ, (255, 60, 0)),   
    (120,         (15, 240, 0)),   
    (500,         (0, 100, 255)),  
    (2000,        (255, 0, 240)),  
    (8000,        (255, 255, 0)),  
    (MAX_FREQ_HZ, (255, 255, 255)) 
]

TRITONE_CONTRAST: GradientType = [
    (MIN_FREQ_HZ, (0, 255, 255)),   
    (250,         (255, 0, 0)),   
    (1000,        (255, 255, 0)),  
    (4000,        (0, 0, 255)),   
    (MAX_FREQ_HZ, (255, 255, 255)) 
]

DEFAULT_FREQ_GRADIENT: GradientType = GOBSMACKED_GRADIENT

PALETTE_PRESETS: Dict[str, GradientType] = {
    "Gobsmacked": GOBSMACKED_GRADIENT,
    "Scientific": ANALYSIS_GRADIENT_SCIENTIFIC,
    "Inferno": WIDE_GRADIENT_INFERNO,
    "Cyberpunk": NEON_GRADIENT_CYBERPUNK,
    "Grayscale": ANALYSIS_GRADIENT_GRAYSCALE,
    "Harmonic 5ths": HARMONIC_FIFTHS,
    "Tritone Contrast": TRITONE_CONTRAST,
}
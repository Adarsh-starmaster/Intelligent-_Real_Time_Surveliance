from pathlib import Path

# ==============================================================================
# DATASET & MODEL CONFIGURATION (EDIT THESE PATHS FOR YOUR KAGGLE DATASET)
# ==============================================================================
# 1. Path to your downloaded & extracted Kaggle dataset root folder
DATASET_PATH = Path(r"D:\Project\intelligent_surveillance\datasets")

# 2. Path to your dataset's data.yaml file (only needed if you convert to YOLO format)
DATASET_YAML_PATH = DATASET_PATH / "data.yaml"

# 3. Path to trained/pretrained YOLO weights
#    - Before training: Path("yolo26n.pt") or Path("yolo11n.pt")
#    - After training on Kaggle dataset: Path("runs/detect/surveillance_train/weights/best.pt")
MODEL_WEIGHTS_PATH = Path("yolo26n.pt")

# 4. Real-time video source:
#    - Use 0 for default webcam
#    - Use an RTSP URL like "rtsp://username:password@192.168.1.10:554/stream1"
#    - Or set to a video file inside your dataset subfolder
VIDEO_SOURCE = str(DATASET_PATH / "Videos" / "Videos" / "sneak" / "UCFCRIME_Burglary035_sneak_1.mp4")

# ==============================================================================
# PROJECT DIRECTORIES & DATABASE PATHS
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent
IMAGES_DIR = BASE_DIR / "images"
MODELS_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "output"
RUNS_DIR = BASE_DIR / "runs"
VIDEOS_DIR = BASE_DIR / "videos"
DB_PATH = BASE_DIR / "incidents.db"

# ==============================================================================
# SURVEILLANCE THRESHOLDS & PARAMETERS
# ==============================================================================
CONFIDENCE_THRESHOLD = 0.25
LOITERING_SECONDS = 3.0        # Seconds a tracked person stays stationary
ABANDONED_SECONDS = 5.0        # Seconds an unattended object stays stationary
SNAPSHOT_COOLDOWN_SECONDS = 5.0 # Minimum seconds between snapshots for same event/track

RESTRICTED_ZONE_POLYGON = [
    (100, 100),
    (540, 100),
    (540, 380),
    (100, 380),
]

COUNTING_LINE = ((320, 50), (320, 430))

PERSON_CLASS_ID = 0
ABANDONED_OBJECT_CLASS_IDS = {24, 26, 28}
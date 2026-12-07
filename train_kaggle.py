from pathlib import Path
from ultralytics import YOLO
from config import DATASET_YAML_PATH, MODEL_WEIGHTS_PATH, RUNS_DIR


def train_on_kaggle_dataset(data_yaml: Path = DATASET_YAML_PATH, weights: Path = MODEL_WEIGHTS_PATH,
                            epochs: int = 50, imgsz: int = 640, batch: int = 16) -> Path:
    yaml_file = Path(data_yaml)
    if not yaml_file.exists():
        raise FileNotFoundError(f"Dataset YAML not found at: {yaml_file}. Update config.py first.")
    model = YOLO(str(weights))
    results = model.train(data=str(yaml_file), epochs=epochs, imgsz=imgsz, batch=batch,
                          project=str(RUNS_DIR / "detect"), name="surveillance_train", exist_ok=True)
    best_weights = Path(results.save_dir) / "weights" / "best.pt"
    print(f"Training complete. Best weights: {best_weights}")
    return best_weights


if __name__ == "__main__":
    train_on_kaggle_dataset()

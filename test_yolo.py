from pathlib import Path
import cv2
from ultralytics import YOLO
from config import IMAGES_DIR, MODEL_WEIGHTS_PATH, OUTPUT_DIR


def main() -> None:
    model = YOLO(str(MODEL_WEIGHTS_PATH))
    sample_img = Path("bus.jpg")
    if not sample_img.exists():
        candidates = list(IMAGES_DIR.glob("*.jpg")) + list(IMAGES_DIR.glob("*.png"))
        if not candidates:
            print("No sample image found.")
            return
        sample_img = candidates[0]
    results = model(str(sample_img))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / f"test_{sample_img.name}"
    cv2.imwrite(str(out_path), results[0].plot())
    print(f"Saved prediction to: {out_path}")


if __name__ == "__main__":
    main()

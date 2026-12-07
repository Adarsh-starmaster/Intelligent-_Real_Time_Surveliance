from pathlib import Path
import shutil
from config import DATASET_PATH, MODEL_WEIGHTS_PATH, OUTPUT_DIR
from main import run_surveillance

VIDEOS_ROOT = DATASET_PATH / "Videos" / "Videos"
ACTION_FOLDERS = [
    "fall", "grab", "gun", "hit", "kick", "lying_down",
    "run", "sit", "sneak", "stand", "struggle", "throw", "walk",
]
MAX_VIDEOS_PER_FOLDER = 1  # Change to e.g. 3 or None for all videos


def run_all_folders(save_video: bool = True) -> None:
    for folder in ACTION_FOLDERS:
        folder_path = VIDEOS_ROOT / folder
        if not folder_path.exists():
            continue

        videos = sorted(folder_path.glob("*.mp4"))
        if MAX_VIDEOS_PER_FOLDER is not None:
            videos = videos[:MAX_VIDEOS_PER_FOLDER]

        for vid in videos:
            print(f"=== Processing [{folder}] {vid.name} ===")
            run_surveillance(
                source=str(vid),
                weights=str(MODEL_WEIGHTS_PATH),
                save_video=save_video,
            )

            # Archive generated output files per clip so they don't overwrite each other
            clip_out = OUTPUT_DIR / "batch_runs" / folder / vid.stem
            clip_out.mkdir(parents=True, exist_ok=True)
            for item in OUTPUT_DIR.iterdir():
                if item.name == "batch_runs" or item.name == "surveillance_events.log":
                    continue
                dest = clip_out / item.name
                if dest.exists():
                    if dest.is_dir():
                        shutil.rmtree(dest)
                    else:
                        dest.unlink()
                shutil.move(str(item), str(dest))


if __name__ == "__main__":
    run_all_folders(save_video=True)
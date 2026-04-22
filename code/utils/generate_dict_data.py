import json
from pathlib import Path
import random
import shutil

def find_project_root(marker='data'):
    """
    Robustly finds the project root directory by searching upwards for a marker folder.

    Args:
        marker (str): The name of a folder that indicates the project root.

    Returns:
        Path: The path to the project root directory.

    Raises:
        FileNotFoundError: If the project root cannot be located.
    """
    current_path = Path.cwd()
    for parent in [current_path] + list(current_path.parents):
        if (parent / marker).exists():
            return parent
    raise FileNotFoundError(f"Could not find project root containing '{marker}' folder.")

def main():
    """
    Generates data for a web application's dictionary page.

    This script scans processed data directories, randomly selects one sample image
    per character class, copies both the original and its corresponding skeletonized
    version to a web-accessible static directory, and creates a JSON file that maps
    each class ID to its new image paths. This allows a web frontend to easily
    display a visual dictionary of all characters.
    """
    print("--- Generating dictionary data and copying sample images ---")

    try:
        ROOT_DIR = find_project_root()
        PROCESSED_DIR = ROOT_DIR / 'data' / 'processed'
        SKELETON_DIR = ROOT_DIR / 'data' / 'normalized' 

        JSON_OUTPUT_DIR = ROOT_DIR / 'app' / 'static' / 'data'
        JSON_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        JSON_OUTPUT_PATH = JSON_OUTPUT_DIR / 'dictionary_samples.json'

        IMAGE_OUTPUT_DIR = ROOT_DIR / 'app' / 'static' / 'img' / 'dictionary_samples'

        if IMAGE_OUTPUT_DIR.exists():
            print(f"  - Cleaning up old images in: {IMAGE_OUTPUT_DIR}")
            shutil.rmtree(IMAGE_OUTPUT_DIR)
        
        print(f"  - Creating new image directory: {IMAGE_OUTPUT_DIR}")
        IMAGE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    except FileNotFoundError as e:
        print(f"Error: {e}")
        return

    supported_extensions = ['.png', '.jpg', '.jpeg']
    dictionary_samples = []

    dataset_dirs = [d for d in PROCESSED_DIR.iterdir() if d.is_dir() and d.name in ['cuneiform_cdli', 'jgw_hust_obc_deciphered']]
    if not dataset_dirs:
        print(f"Error: No dataset directories found in {PROCESSED_DIR}")
        return

    print(f"Found datasets: {[d.name for d in dataset_dirs]}")

    for dataset_dir in dataset_dirs:
        dataset_name = dataset_dir.name
        class_dirs = [d for d in dataset_dir.iterdir() if d.is_dir()]

        print(f"  - Processing {dataset_name} with {len(class_dirs)} classes...")

        for class_dir in class_dirs:
            class_name = class_dir.name
            
            image_paths = [p for p in class_dir.rglob('*') if p.suffix.lower() in supported_extensions]
            if not image_paths:
                continue

            chosen_image_path = random.choice(image_paths)
            safe_class_name = class_name.replace('(', '_').replace(')', '').replace('/', '_')

            new_filename = f"{dataset_name}_{safe_class_name}{chosen_image_path.suffix}"
            destination_path = IMAGE_OUTPUT_DIR / new_filename
            shutil.copy(chosen_image_path, destination_path)
            relative_path_for_json = destination_path.relative_to(ROOT_DIR / 'app' / 'static').as_posix()

            skeleton_path_for_json = None
            relative_to_processed = chosen_image_path.relative_to(PROCESSED_DIR)

            skeleton_relative_path = relative_to_processed.with_suffix('.png')
            skeleton_source_path = SKELETON_DIR / skeleton_relative_path

            if skeleton_source_path.exists():
                skeleton_filename = f"{dataset_name}_{safe_class_name}_skeleton{skeleton_source_path.suffix}"
                skeleton_dest_path = IMAGE_OUTPUT_DIR / skeleton_filename
                shutil.copy(skeleton_source_path, skeleton_dest_path)
                skeleton_path_for_json = skeleton_dest_path.relative_to(ROOT_DIR / 'app' / 'static').as_posix()
            else:
                print(f"    - WARNING: Skeleton not found for '{chosen_image_path.name}'. Looked for '{skeleton_source_path.name}' in '{SKELETON_DIR}'.")

            dictionary_samples.append({
                "id": class_name,
                "dataset": dataset_name,
                "path": relative_path_for_json,
                "skeleton_path": skeleton_path_for_json
            })

    dictionary_samples.sort(key=lambda x: (x['dataset'], x['id']))

    with open(JSON_OUTPUT_PATH, 'w', encoding='utf-8') as f:
        json.dump(dictionary_samples, f, indent=4)

    print(f"\nSuccessfully generated dictionary data for {len(dictionary_samples)} classes.")
    print(f"Saved JSON to: {JSON_OUTPUT_PATH}")
    print(f"Copied sample images to: {IMAGE_OUTPUT_DIR}")

if __name__ == '__main__':
    main()
import argparse
import json
import shutil
from pathlib import Path
from tqdm import tqdm

def find_project_root(marker='data'):
    """
    Robustly finds the project root directory by searching upwards for a marker folder.
    This is copied from your utility scripts to ensure consistency.

    Args:
        marker (str): The name of a folder that indicates the project root.

    Returns:
        Path: The path to the project root directory.

    Raises:
        FileNotFoundError: If the project root cannot be located.
    """
    current_path = Path.cwd()
    for parent in [current_path] + list(current_path.parents):
        if (parent / marker).exists() and (parent / 'code').exists():
            return parent
    raise FileNotFoundError(f"Could not find project root containing '{marker}' and 'code' folders.")

def main():
    """
    Scans a data split JSON file and duplicates all files from the 'train' split
    into a new directory, preserving the folder structure.
    """
    parser = argparse.ArgumentParser(
        description="Duplicate the training split files into a new directory for submission.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        '--json-path',
        type=Path,
        required=True, # Make it required to be explicit
        help="Path to the data split JSON file (e.g., 'reproducibility/data_split.json')."
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        required=True, # Make it required
        help="Directory to copy the training files into (e.g., 'submission_training_data')."
    )
    # <<< NEW ARGUMENT >>>
    # This is the key change: we now ask the user for the source base directory.
    parser.add_argument(
        '--source-base-dir',
        type=Path,
        required=True,
        help="The base directory of the source files, used to determine the destination structure (e.g., 'data/processed' for images or 'data/graph_data' for graphs)."
    )
    args = parser.parse_args()

    try:
        ROOT_DIR = find_project_root()
        print(f"Project root found at: {ROOT_DIR}")
    except FileNotFoundError as e:
        print(f"Error: {e}")
        return

    json_full_path = ROOT_DIR / args.json_path
    output_full_path = ROOT_DIR / args.output_dir

    if not json_full_path.exists():
        print(f"Error: The data split file does not exist at '{json_full_path}'")
        print("Please ensure the path is correct and the file has been generated.")
        return

    if output_full_path.exists():
        print(f"Warning: Output directory '{output_full_path}' already exists.")
        user_input = input("Do you want to clear it and continue? (y/n): ").lower()
        if user_input == 'y':
            print("Clearing existing output directory...")
            shutil.rmtree(output_full_path)
        else:
            print("Operation cancelled by user.")
            return
    
    output_full_path.mkdir(parents=True, exist_ok=True)

    print(f"Loading data split from: {json_full_path}")
    with open(json_full_path, 'r', encoding='utf-8') as f:
        data_split = json.load(f)

    if 'train' not in data_split:
        print("Error: 'train' split not found in the JSON file.")
        return

    # <<< MODIFIED LINE >>>
    # Instead of being hardcoded, this path now comes from the command-line argument.
    data_base_dir = ROOT_DIR / args.source_base_dir
    print(f"Using source base directory: {data_base_dir}")

    train_data = data_split['train']
    all_train_files = []
    for dataset_name, classes in train_data.items():
        for class_name, file_paths in classes.items():
            all_train_files.extend(file_paths)

    print(f"Found {len(all_train_files)} total files in the training split to copy.")

    copied_count = 0
    skipped_count = 0

    for src_path_str in tqdm(all_train_files, desc="Copying training files"):
        src_path = Path(src_path_str)

        if not src_path.is_absolute():
            src_path = ROOT_DIR / src_path

        if not src_path.exists():
            print(f"\nWarning: Source file not found, skipping: {src_path}")
            skipped_count += 1
            continue

        try:
            relative_path = src_path.relative_to(data_base_dir)
            dest_path = output_full_path / relative_path
            
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            
            shutil.copy2(src_path, dest_path)
            copied_count += 1
        except ValueError:
            print(f"\nWarning: Path '{src_path}' is not in the expected base directory '{data_base_dir}'. Skipping.")
            skipped_count += 1
            continue
        except Exception as e:
            print(f"\nError copying file {src_path}: {e}")
            skipped_count += 1
            continue

    print("\n--- Operation Complete ---")
    print(f"Successfully copied: {copied_count} files.")
    print(f"Skipped (not found or error): {skipped_count} files.")
    print(f"Training data has been duplicated into: '{output_full_path}'")

if __name__ == '__main__':
    main()
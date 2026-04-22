import os
import shutil
import pandas as pd
from pathlib import Path
from tqdm import tqdm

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

def process_dataset(root_dir, dataset_name, metadata_filename):
    """
    Processes a single dataset by organizing its raw images into class-based folders.

    It reads a metadata CSV, and for each entry, copies the corresponding image
    from the raw directory to a new sub-folder in the processed directory named
    after its class label.

    Args:
        root_dir (Path): The project root directory.
        dataset_name (str): The name of the dataset folder in 'raw' and 'processed'.
        metadata_filename (str): The name of the metadata CSV file.
    """
    print(f"\n--- Processing dataset: {dataset_name} ---")
    
    RAW_DIR = root_dir / 'data' / 'raw' / dataset_name
    PROCESSED_DIR = root_dir / 'data' / 'processed' / dataset_name
    METADATA_FILE = RAW_DIR / metadata_filename

    if not METADATA_FILE.exists():
        print(f"Metadata file not found: {METADATA_FILE}. Skipping this dataset.")
        return

    df = pd.read_csv(METADATA_FILE)
    print(f"Found {len(df)} records in {metadata_filename}.")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    
    for index, row in tqdm(df.iterrows(), total=df.shape[0], desc=f"Copying {dataset_name} images"):
        image_filename = row['id_text']
        class_label = str(row['label'])
        src_path = RAW_DIR / 'images' / image_filename
        dest_dir = PROCESSED_DIR / class_label
        dest_dir.mkdir(exist_ok=True)
        dest_path = dest_dir / image_filename
        
        if src_path.exists():
            shutil.copy2(src_path, dest_path)
        else:
            print(f"Warning: Source image not found and will be skipped: {src_path}")

def main():
    """
    Main function to run the preprocessing for all datasets.

    This script organizes raw data into a structured 'processed' directory, creating
    a clean directory structure where each image is placed in a sub-folder
    named after its class label.
    """
    print("--- Starting Data Preprocessing Script (v2) ---")
    
    try:
        ROOT_DIR = find_project_root()
        print(f"Project Root: {ROOT_DIR}")
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Please run this script from within the FYP project directory.")
        return

    PROCESSED_BASE_DIR = ROOT_DIR / 'data' / 'processed'

    if PROCESSED_BASE_DIR.exists():
        print(f"\nWARNING: The directory '{PROCESSED_BASE_DIR}' already exists.")
        response = input("Do you want to remove it and start over? (y/n): ").lower()
        if response == 'y':
            print("Removing existing 'processed' directory...")
            shutil.rmtree(PROCESSED_BASE_DIR)
        else:
            print("Operation cancelled. If you want to fix existing data, use 'fix_folder_names.py'.")
            return
            
    PROCESSED_BASE_DIR.mkdir(parents=True, exist_ok=True)

    process_dataset(ROOT_DIR, 'cuneiform_cdli', 'cuneiform_metadata.csv')
    process_dataset(ROOT_DIR, 'jgw_hust_obc_deciphered', 'obc_metadata.csv')
    
    print("\n--- Preprocessing complete! ---")
    print(f"Data has been organized in: {PROCESSED_BASE_DIR}")

if __name__ == '__main__':
    main()
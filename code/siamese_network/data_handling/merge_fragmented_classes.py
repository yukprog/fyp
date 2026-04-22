import os
import shutil
from pathlib import Path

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
    Main function to find, merge, and rename fragmented class folders.

    This utility script fixes a data structure issue where a single class might be
    split into two folders (e.g., 'P12345' and 'P12345.jpg'). It scans for
    folders with image extensions in their names, and either merges their contents
    into a correctly named folder or renames them.
    """
    print("--- Starting Class Merge and Cleanup Script ---")

    try:
        ROOT_DIR = find_project_root()
        CUNEIFORM_PROCESSED_DIR = ROOT_DIR / 'data' / 'processed' / 'cuneiform_cdli'
        print(f"Project Root: {ROOT_DIR}")
        print(f"Scanning Directory: {CUNEIFORM_PROCESSED_DIR}\n")
    except FileNotFoundError as e:
        print(f"Error: {e}")
        return

    if not CUNEIFORM_PROCESSED_DIR.exists():
        print(f"Error: Directory '{CUNEIFORM_PROCESSED_DIR}' not found. Nothing to fix.")
        return

    bad_suffixes = ['.jpg', '.jpeg', '.png']
    merged_count = 0
    renamed_count = 0

    for source_path in list(CUNEIFORM_PROCESSED_DIR.iterdir()):
        if source_path.is_dir() and source_path.suffix.lower() in bad_suffixes:
            
            target_path = source_path.with_suffix('')
            print(f"Found problematic folder: '{source_path.name}'")
            
            if target_path.exists() and target_path.is_dir():
                print(f"  - Target folder '{target_path.name}' exists. Merging content...")
                
                for file_to_move in source_path.iterdir():
                    dest_file_path = target_path / file_to_move.name
                    
                    if dest_file_path.exists():
                        print(f"    - Warning: File '{file_to_move.name}' already exists in target. Skipping move.")
                        continue
                    
                    try:
                        shutil.move(str(file_to_move), str(target_path))
                        print(f"    - Moved '{file_to_move.name}'")
                    except Exception as e:
                        print(f"    - Error moving '{file_to_move.name}': {e}")
                
                try:
                    source_path.rmdir()
                    print(f"  - Successfully deleted empty source folder '{source_path.name}'.")
                    merged_count += 1
                except OSError as e:
                    print(f"  - Error deleting source folder '{source_path.name}': {e}")
            
            else:
                print(f"  - Target folder '{target_path.name}' does not exist. Renaming.")
                try:
                    source_path.rename(target_path)
                    print(f"  - Successfully renamed to '{target_path.name}'.")
                    renamed_count += 1
                except OSError as e:
                    print(f"  - Error renaming folder: {e}")

    if (merged_count + renamed_count) == 0:
        print("\nNo fragmented or misnamed class folders found. Directory structure appears correct.")
    else:
        print(f"\n--- Cleanup Complete! ---")
        print(f"  - Merged {merged_count} fragmented class folders.")
        print(f"  - Renamed {renamed_count} simple misnamed folders.")

if __name__ == '__main__':
    main()
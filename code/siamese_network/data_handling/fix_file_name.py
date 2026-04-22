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
    Main function to find and rename misnamed directories.

    This utility script corrects a specific data preprocessing error where class
    folders were incorrectly named with a file extension (e.g., 'P123456.jpg'
    instead of 'P123456'). It iterates through a target directory, identifies
    such folders, and renames them by stripping the extension.
    """
    print("--- Starting Folder Name Cleanup Script ---")

    try:
        ROOT_DIR = find_project_root()
        CUNEIFORM_PROCESSED_DIR = ROOT_DIR / 'data' / 'processed' / 'cuneiform_cdli'
        print(f"Project Root: {ROOT_DIR}")
        print(f"Scanning Directory: {CUNEIFORM_PROCESSED_DIR}")
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Please run this script from within the FYP project directory.")
        return

    if not CUNEIFORM_PROCESSED_DIR.exists():
        print(f"Error: Directory '{CUNEIFORM_PROCESSED_DIR}' not found. Nothing to fix.")
        return

    misnamed_folders_found = 0
    
    for item_path in CUNEIFORM_PROCESSED_DIR.iterdir():
        if item_path.is_dir() and item_path.suffix.lower() == '.jpg':
            misnamed_folders_found += 1
            
            new_path = item_path.with_suffix('')
            
            print(f"Found misnamed folder: '{item_path.name}'")
            
            if new_path.exists():
                print(f"  - Warning: Target folder '{new_path.name}' already exists. Skipping rename.")
                continue

            try:
                item_path.rename(new_path)
                print(f"  - Successfully renamed to: '{new_path.name}'")
            except OSError as e:
                print(f"  - Error renaming folder: {e}")

    if misnamed_folders_found == 0:
        print("\nNo misnamed folders with '.jpg' extensions found. Your directory structure looks correct!")
    else:
        print(f"\n--- Cleanup Complete! Renamed {misnamed_folders_found} folders. ---")

if __name__ == '__main__':
    main()
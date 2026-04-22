import json
from pathlib import Path
import argparse
import sys

def find_project_root_for_path(marker='data'):
    """
    Robustly finds the project root directory by searching upwards for a marker folder.

    Args:
        marker (str): The name of a folder that indicates the project root.

    Returns:
        Path: The path to the project root directory.

    Raises:
        FileNotFoundError: If the project root cannot be located.
    """
    current_path = Path(__file__).resolve()
    for parent in [current_path] + list(current_path.parents):
        if (parent / marker).exists() and (parent / 'code').exists():
            return parent
    raise FileNotFoundError(f"Could not find project root. Make sure it contains a '{marker}' folder.")

def load_paths_from_json(json_path, dataset_names, split, project_root):
    """
    Loads a flat list of file paths from a JSON split file for a specific split and datasets.

    Args:
        json_path (str or Path): The path to the JSON split file, relative to the project root.
        dataset_names (list[str]): A list of dataset names to include.
        split (str): The name of the split to load ('train', 'val', or 'test').
        project_root (Path): The absolute path to the project root.

    Returns:
        list[str]: A list of file paths.
    """
    paths = []
    try:
        with open(project_root / json_path, 'r') as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"Warning: JSON file not found at {project_root / json_path}")
        return []

    for name in dataset_names:
        if split in data and name in data[split]:
            paths.extend(data[split][name])
        else:
            print(f"Info: Dataset '{name}' or split '{split}' not found in {json_path}.")
            
    return paths

def main(args):
    """
    Main function to run the data mismatch diagnostic.

    It iterates through 'train', 'val', and 'test' splits, comparing the file
    stems from the visual data JSON with those from the structural data JSON.
    It reports any files present in the visual set that are missing from the
    structural set and offers to save a log of the mismatches.
    """
    try:
        project_root = find_project_root_for_path()
    except FileNotFoundError as e:
        print(f"Error: {e}")
        sys.exit(1)

    print("--- Data Mismatch Diagnostic Tool ---")
    print(f"Project Root: {project_root}")
    print(f"Visual JSON: {args.visual_json_path}")
    print(f"Structural JSON: {args.structural_json_path}")
    print(f"Datasets to check: {', '.join(args.dataset_names)}\n")
    
    total_mismatches = 0

    for split in ['train', 'val', 'test']:
        print(f"--- Checking '{split}' split ---")

        visual_paths = load_paths_from_json(args.visual_json_path, args.dataset_names, split, project_root)
        structural_paths = load_paths_from_json(args.structural_json_path, args.dataset_names, split, project_root)

        if not visual_paths:
            print(f"No visual data found for the '{split}' split. Skipping.\n")
            continue

        if not structural_paths:
            print(f"CRITICAL: No structural data found for the '{split}' split. All {len(visual_paths)} images will be considered mismatched.\n")
            mismatched_images = visual_paths
        else:
            graph_stems = {Path(p).stem for p in structural_paths}
            print(f"Found {len(visual_paths)} images and {len(graph_stems)} unique structural graphs.")

            mismatched_images = [
                img_path for img_path in visual_paths if Path(img_path).stem not in graph_stems
            ]

        if mismatched_images:
            num_mismatched = len(mismatched_images)
            total_mismatches += num_mismatched
            
            print(f"\n!!! Found {num_mismatched} images in '{split}' split without a matching graph file. !!!")
            
            print("\nSample of mismatched image paths (up to 20):")
            for i, path in enumerate(mismatched_images[:20]):
                print(f"  {i+1:2d}: {path}")

            save_choice = input(f"\nDo you want to save the full list of {num_mismatched} mismatched paths to a file? (y/n): ").lower()
            if save_choice == 'y':
                output_filename = f"mismatch_log_{split}.txt"
                with open(output_filename, 'w') as f:
                    for path in mismatched_images:
                        f.write(f"{path}\n")
                print(f"Full list saved to '{output_filename}' in your current directory.")
        else:
            print("All images have a matching graph file. Perfect alignment!")
        
        print("-" * (len(split) + 18) + "\n")

    if total_mismatches == 0:
        print("Overall check complete. No data mismatches found across all splits!")
    else:
        print(f"Check complete. A total of {total_mismatches} mismatches were found. Please review the log files.")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Diagnose data mismatches between visual and structural JSON files.")
    parser.add_argument('--visual_json_path', type=str, required=True, help="Path to the JSON file for visual data (e.g., data_split.json).")
    parser.add_argument('--structural_json_path', type=str, required=True, help="Path to the JSON file for structural data (e.g., graph_split.json).")
    parser.add_argument('--dataset_names', type=str, nargs='+', required=True, help="List of dataset names to check (e.g., jgw_hust_obc_deciphered).")
    
    args = parser.parse_args()
    main(args)
import json
from pathlib import Path
from collections import defaultdict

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
    Creates a synchronized data split file for graph data based on an existing image data split.

    This script reads a canonical image split JSON file, transforms each image path
    into its corresponding graph file path (.pt), and verifies that the graph file
    exists. It then saves a new JSON file with the exact same structure but containing
    the paths to the graph files. This ensures perfect alignment between the visual
    and structural data modalities for dual-branch models.
    """
    print("--- Creating SYNCHRONIZED graph split from image split (v5) ---")
    
    try:
        ROOT_DIR = find_project_root()
        IMAGE_DATA_DIR = ROOT_DIR / 'data' / 'processed'
        GRAPH_DATA_DIR = ROOT_DIR / 'data' / 'graph_data'
        REPRODUCIBILITY_DIR = ROOT_DIR / 'reproducibility'
        
        IMAGE_SPLIT_PATH = REPRODUCIBILITY_DIR / 'data_split.json'
        GRAPH_SPLIT_PATH = REPRODUCIBILITY_DIR / 'graph_split.json'
    except FileNotFoundError as e:
        print(f"Error: {e}")
        return

    if not IMAGE_SPLIT_PATH.exists():
        print(f"Error: The source image split file does not exist at '{IMAGE_SPLIT_PATH}'")
        print("Please run 'create_data_split.py' first to generate it.")
        return

    print(f"Loading canonical image split from: {IMAGE_SPLIT_PATH}")
    with open(IMAGE_SPLIT_PATH, 'r', encoding='utf-8') as f:
        image_split_data = json.load(f)

    print("Transforming image paths to graph paths to create a synchronized split...")
    final_graph_split = {
        "train": defaultdict(dict),
        "val": defaultdict(dict),
        "test": defaultdict(dict)
    }

    for split_name, datasets in image_split_data.items():
        for dataset_name, classes in datasets.items():
            for class_name, image_paths in classes.items():
                graph_paths = []
                for image_path_str in image_paths:
                    image_path = Path(image_path_str)
                    
                    try:
                        relative_path = image_path.relative_to(IMAGE_DATA_DIR)
                    except ValueError:
                        print(f"Warning: Path '{image_path}' is not in the expected directory '{IMAGE_DATA_DIR}'. Skipping.")
                        continue
                        
                    graph_path = GRAPH_DATA_DIR / relative_path.with_suffix('.pt')
                    
                    if graph_path.exists():
                        graph_paths.append(str(graph_path))
                    else:
                        print(f"Warning: Missing graph file for image '{image_path_str}'. Expected at '{graph_path}'.")

                if graph_paths:
                    final_graph_split[split_name][dataset_name][class_name] = graph_paths

    with open(GRAPH_SPLIT_PATH, 'w', encoding='utf-8') as f:
        json.dump(final_graph_split, f, indent=4)
        
    print(f"\nSuccessfully created and saved SYNCHRONIZED graph split to: {GRAPH_SPLIT_PATH}")
    
    print("\n--- Verification ---")
    image_train_files = sum(len(c) for d in image_split_data['train'].values() for c in d.values())
    graph_train_files = sum(len(c) for d in final_graph_split['train'].values() for c in d.values())
    
    image_val_files = sum(len(c) for d in image_split_data['val'].values() for c in d.values())
    graph_val_files = sum(len(c) for d in final_graph_split['val'].values() for c in d.values())

    image_test_files = sum(len(c) for d in image_split_data['test'].values() for c in d.values())
    graph_test_files = sum(len(c) for d in final_graph_split['test'].values() for c in d.values())
    
    print(f"  Split  | Image Files | Graph Files | Match")
    print(f"  -------------------------------------------")
    print(f"  Train  | {image_train_files:<11} | {graph_train_files:<11} | {image_train_files == graph_train_files}")
    print(f"  Val    | {image_val_files:<11} | {graph_val_files:<11} | {image_val_files == graph_val_files}")
    print(f"  Test   | {image_test_files:<11} | {graph_test_files:<11} | {image_test_files == graph_test_files}")

    if image_train_files != graph_train_files or image_val_files != graph_val_files:
        print("\nWARNING: Mismatch in file counts. Some graph files might be missing. Check warnings above.")
    else:
        print("\nSUCCESS: File counts match perfectly across all splits.")

if __name__ == '__main__':
    main()
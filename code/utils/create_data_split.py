import json
from pathlib import Path
import random
from collections import defaultdict
import math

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

def create_splits(item_list, split_ratios=(0.6, 0.2, 0.2), seed=42, is_unseen=False):
    """
    Splits a list of items for a single class into train, validation, and test sets.

    This function handles both "seen" and "unseen" classes differently:
    - Seen classes are split into train/val/test according to `split_ratios`,
      with robust logic to ensure that small classes still contribute at least
      one sample to each non-zero split.
    - Unseen classes are split 50/50 between validation and test sets only,
      with no items allocated to the training set.

    Args:
        item_list (list): The list of file paths for a single class.
        split_ratios (tuple): A (train, val, test) tuple of ratios for seen classes.
        seed (int): A random seed for shuffling to ensure reproducibility.
        is_unseen (bool): Flag indicating if the class is from an "unseen" dataset.

    Returns:
        tuple[list, list, list]: A tuple of (train_items, val_items, test_items).
    """
    total_items = len(item_list)
    local_random = random.Random(seed)
    local_random.shuffle(item_list)

    if is_unseen:
        if total_items < 2:
            return [], item_list, []
        
        n_val = math.ceil(total_items * 0.5)
        val_items = item_list[:n_val]
        test_items = item_list[n_val:]
        return [], val_items, test_items

    assert round(sum(split_ratios)) == 1.0, "Split ratios for seen classes must sum to 1."
    
    if total_items < 3:
        return item_list, [], []

    n_train = int(total_items * split_ratios[0])
    n_val = int(total_items * split_ratios[1])
    
    if split_ratios[1] > 0 and n_val == 0:
        n_val = 1
        
    n_test = total_items - n_train - n_val
    
    if split_ratios[2] > 0 and n_test == 0 and (total_items - n_train - n_val) > 0:
        n_test = 1

    n_train = total_items - n_val - n_test
    
    if n_train < 1:
        n_train = 1
        if n_test > n_val and n_test > 0:
            n_test -= 1
        elif n_val > 0:
            n_val -= 1

    train_end = n_train
    val_end = n_train + n_val

    train_items = item_list[:train_end]
    val_items = item_list[train_end:val_end]
    test_items = item_list[val_end:]
    
    return train_items, val_items, test_items

def main():
    """
    Creates a reproducible, stratified data split for metric learning.

    This script scans the processed data directory, groups all images by class,
    and then splits the images within each class into training, validation, and
    test sets. The resulting file structure is saved to a single JSON file, which
    serves as the source of truth for all data loaders, ensuring that experiments
    are repeatable.
    """
    print("--- Creating reproducible STRATIFIED data splits (v4) ---")
    
    try:
        ROOT_DIR = find_project_root()
        PROCESSED_DIR = ROOT_DIR / 'data' / 'processed'
        REPRODUCIBILITY_DIR = ROOT_DIR / 'reproducibility'
        REPRODUCIBILITY_DIR.mkdir(exist_ok=True)
        OUTPUT_PATH = REPRODUCIBILITY_DIR / 'data_split_wif_unseen.json'
    except FileNotFoundError as e:
        print(f"Error: {e}")
        return

    supported_extensions = ['.png', '.jpg', '.jpeg']
    
    all_images_by_class = defaultdict(lambda: defaultdict(list))
    
    dataset_dirs = [d for d in PROCESSED_DIR.iterdir() if d.is_dir()]
    if not dataset_dirs:
        print(f"Error: No dataset directories found in {PROCESSED_DIR}")
        return
        
    print(f"Found datasets: {[d.name for d in dataset_dirs]}")

    for dataset_dir in dataset_dirs:
        dataset_name = dataset_dir.name
        if dataset_name in ['old_cuneiform_cdli', 'old_jgw_hust_obc_deciphered']:
            continue
        class_dirs = [d for d in dataset_dir.iterdir() if d.is_dir()]
        
        for class_dir in class_dirs:
            class_name = class_dir.name
            image_paths = [str(p) for p in class_dir.rglob('*') if p.suffix.lower() in supported_extensions]
            if image_paths:
                all_images_by_class[dataset_name][class_name] = image_paths

    final_split = {
        "train": defaultdict(dict),
        "val": defaultdict(dict),
        "test": defaultdict(dict)
    }

    for dataset_name, classes in all_images_by_class.items():
        print(f"\nProcessing dataset: {dataset_name}")
        class_names = list(classes.keys())

        is_unseen_dataset = (dataset_name == "unseen_classes")

        print(f"Found {len(class_names)} total classes.")
        
        for i, class_name in enumerate(class_names):
            image_paths = classes[class_name]
            
            train_imgs, val_imgs, test_imgs = create_splits(
                image_paths, 
                seed=42 + i, 
                is_unseen=is_unseen_dataset
            )
            
            if train_imgs:
                final_split["train"][dataset_name][class_name] = train_imgs
            if val_imgs:
                final_split["val"][dataset_name][class_name] = val_imgs
            if test_imgs:
                final_split["test"][dataset_name][class_name] = test_imgs

    with open(OUTPUT_PATH, 'w', encoding='utf-8') as f:
        json.dump(final_split, f, indent=4)
        
    print(f"\nSuccessfully created and saved stratified data split to: {OUTPUT_PATH}")
    
    print("\n--- Verification ---")
    for dataset_name in all_images_by_class.keys():
        print(f"Verifying splits for dataset: '{dataset_name}'")
        total_cls = len(all_images_by_class[dataset_name])
        train_classes = len(final_split["train"].get(dataset_name, {}))
        val_classes = len(final_split["val"].get(dataset_name, {}))
        test_classes = len(final_split["test"].get(dataset_name, {}))
        print(f"  - Total splittable classes (>2 images): {val_classes + test_classes}")
        print(f"  - Training classes:   {train_classes} / {total_cls}")
        print(f"  - Validation classes: {val_classes} / {total_cls}")
        print(f"  - Test classes:       {test_classes} / {total_cls}")
        if not (val_classes and test_classes):
             print("  - WARNING: Validation or Test split has zero classes.")
        else:
             print("  - SUCCESS: All splits have a good distribution of classes.")

if __name__ == '__main__':
    main()
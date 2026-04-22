import os
import cv2
import albumentations as A
import shutil
from tqdm import tqdm

SOURCE_DIR = "data/processed/old_cuneiform_cdli"
OUTPUT_DIR = "data/processed/cuneiform_cdli"
NUM_AUGMENTATIONS_PER_IMAGE = 15

transform = A.Compose([
    A.ElasticTransform(p=1.0, alpha=300, sigma=200 * 0.05, alpha_affine=100 * 0.03, border_mode=cv2.BORDER_CONSTANT, value=255),
    A.ShiftScaleRotate(p=0.8, shift_limit=0.03125, scale_limit=0.1, rotate_limit=1, border_mode=cv2.BORDER_CONSTANT, value=255),
])

def augment_images_nested():
    """
    Augments a dataset where each image represents a unique class.

    This script walks through a source directory, treats each individual image file
    as a distinct class, creates a new subdirectory for it, copies the original
    image into that subdirectory, and then generates a specified number of
    augmented versions of that image within the same subdirectory. This is useful
    for datasets where each sample is unique and needs to be expanded into its own class.
    """
    if not os.path.isdir(SOURCE_DIR):
        print(f"Error: The source directory '{SOURCE_DIR}' was not found.")
        print("Please update the SOURCE_DIR variable in the script.")
        return

    print(f"Scanning source directory: '{SOURCE_DIR}'")
    print(f"Augmented sub-classes will be saved to: '{OUTPUT_DIR}'")

    total_images_found = 0
    total_files_generated = 0

    dir_walk = list(os.walk(SOURCE_DIR))
    if not any(dir_walk):
        print(f"Warning: Source directory '{SOURCE_DIR}' is empty or could not be read.")
        return

    for dirpath, _, filenames in tqdm(dir_walk, desc="Processing Parent Classes"):
        image_files = [f for f in filenames if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

        if not image_files:
            continue

        for filename in tqdm(image_files, desc=f"Creating Sub-classes in {os.path.basename(dirpath)}", leave=False):
            total_images_found += 1
            image_path = os.path.join(dirpath, filename)
            base_name, extension = os.path.splitext(filename)

            OUTPUT_DIR_CONCAT = os.path.join(OUTPUT_DIR, base_name)
            os.makedirs(OUTPUT_DIR_CONCAT, exist_ok=True)

            shutil.copy2(image_path, OUTPUT_DIR_CONCAT)
            total_files_generated += 1

            image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
            if image is None:
                print(f"\nWarning: Could not read image {image_path}. Skipping augmentations.")
                continue

            for i in range(NUM_AUGMENTATIONS_PER_IMAGE):
                augmented = transform(image=image)
                augmented_image = augmented['image']

                new_filename = f"{base_name}_aug_{i}{extension}"
                output_path = os.path.join(OUTPUT_DIR_CONCAT, new_filename)
                cv2.imwrite(output_path, augmented_image)
                total_files_generated += 1

    print("\n--- Augmentation and Sub-Classing Complete ---")
    print(f"Total unique images (sub-classes) found: {total_images_found}")
    print(f"Total files generated (originals + augmentations): {total_files_generated}")
    print(f"Each sub-class now contains {1 + NUM_AUGMENTATIONS_PER_IMAGE} samples.")
    print(f"Output dataset is ready at: '{OUTPUT_DIR}'")

if __name__ == "__main__":
    if "path/to/your" in SOURCE_DIR or "path/to/your" in OUTPUT_DIR:
        print("!!! Configuration Needed !!!")
        print("Please edit the script and set the SOURCE_DIR and OUTPUT_DIR variables.")
    else:
        augment_images_nested()
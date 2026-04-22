import os
import cv2
import albumentations as A
import shutil
from tqdm import tqdm
import random
import numpy as np

SOURCE_DATA_ROOT = "data/processed/old_jgw_hust_obc_deciphered"
OUTPUT_DATA_ROOT = "data/processed/jgw_hust_obc_deciphered"
TARGET_SAMPLE_COUNT = 20

transform = A.Compose([
    A.ElasticTransform(p=1.0, alpha=100, sigma=10, alpha_affine=100 * 0.03, border_mode=cv2.BORDER_CONSTANT, value=255),
    A.ShiftScaleRotate(p=0.8, shift_limit=0.03125, scale_limit=0.1, rotate_limit=1, border_mode=cv2.BORDER_CONSTANT, value=255),
])

def imread_unicode(path, flags=cv2.IMREAD_GRAYSCALE):
    """
    Reads an image from a path that may contain non-ASCII characters, providing
    robustness against file corruption.

    Args:
        path (str): The path to the image file.
        flags (int): OpenCV flags for reading the image (e.g., cv2.IMREAD_GRAYSCALE).

    Returns:
        np.ndarray or None: The loaded image as a NumPy array, or None if the
                            file is corrupt, not found, or unreadable.
    """
    try:
        with open(path, 'rb') as f:
            n = np.fromfile(f, dtype=np.uint8)
            img = cv2.imdecode(n, flags)
            return img
    except (IOError, FileNotFoundError):
        return None

def imwrite_unicode(path, image):
    """
    Writes a NumPy image array to a path that may contain non-ASCII characters.

    Args:
        path (str): The destination path for the image file.
        image (np.ndarray): The image to be saved.

    Returns:
        bool: True on success, False on failure.
    """
    try:
        _, buf = cv2.imencode(os.path.splitext(path)[1], image)
        with open(path, 'wb') as f:
            buf.tofile(f)
        return True
    except IOError as e:
        print(f"\nWarning: Could not write image to {path}. Error: {e}")
        return False

def augment_to_target_count():
    """
    Balances a dataset by augmenting classes with fewer samples than a target count.

    This function iterates through class subdirectories in a source location.
    It first copies all valid original images to a new output location. If a class
    has fewer images than `TARGET_SAMPLE_COUNT`, it generates new images by randomly
    applying augmentations to the original ones until the target is met.
    """
    if not os.path.isdir(SOURCE_DATA_ROOT):
        print(f"Error: The source directory '{SOURCE_DATA_ROOT}' was not found.")
        print("Please update the SOURCE_DATA_ROOT variable in the script.")
        return

    try:
        os.makedirs(OUTPUT_DATA_ROOT, exist_ok=True)
    except OSError as e:
        print(f"Error: Could not create output directory '{OUTPUT_DATA_ROOT}'. Error: {e}")
        return

    print(f"Scanning source directory: '{SOURCE_DATA_ROOT}'")
    print(f"Balanced dataset will be saved to: '{OUTPUT_DATA_ROOT}'")
    print(f"Ensuring all classes have at least {TARGET_SAMPLE_COUNT} samples.")

    try:
        class_dirs = [d for d in os.listdir(SOURCE_DATA_ROOT) if os.path.isdir(os.path.join(SOURCE_DATA_ROOT, d))]
    except FileNotFoundError:
        print(f"Error: Could not list directories in '{SOURCE_DATA_ROOT}'. Please check the path.")
        return
        
    if not class_dirs:
        print(f"Warning: No class subdirectories found in '{SOURCE_DATA_ROOT}'.")
        return

    classes_processed = 0
    classes_augmented = 0

    for class_name in tqdm(class_dirs, desc="Processing Classes"):
        source_class_path = os.path.join(SOURCE_DATA_ROOT, class_name)
        output_class_path = os.path.join(OUTPUT_DATA_ROOT, class_name)

        try:
            os.makedirs(output_class_path, exist_ok=True)
        except OSError as e:
            print(f"\nWarning: Could not create class directory '{output_class_path}'. Skipping class. Error: {e}")
            continue

        original_images = [f for f in os.listdir(source_class_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        num_original = len(original_images)

        if num_original == 0:
            continue
        
        classes_processed += 1

        valid_original_images = []
        for img_name in original_images:
            source_path = os.path.join(source_class_path, img_name)
            if imread_unicode(source_path) is not None:
                try:
                    shutil.copy2(source_path, os.path.join(output_class_path, img_name))
                    valid_original_images.append(img_name)
                except (IOError, shutil.Error) as e:
                    print(f"\nWarning: Could not copy {source_path}. Error: {e}")
            else:
                print(f"\nWarning: Corrupt or unreadable image {source_path}. Skipping.")
        
        num_valid_original = len(valid_original_images)
        if num_valid_original == 0:
            print(f"\nWarning: No valid images found in class {class_name}. Skipping augmentation.")
            continue

        if num_valid_original >= TARGET_SAMPLE_COUNT:
            continue
        
        classes_augmented += 1
        num_to_generate = TARGET_SAMPLE_COUNT - num_valid_original

        for i in range(num_to_generate):
            base_image_name = random.choice(valid_original_images)
            base_image_path = os.path.join(source_class_path, base_image_name)

            image = imread_unicode(base_image_path, cv2.IMREAD_GRAYSCALE)
            if image is None:
                print(f"\nWarning: Failed to read base image {base_image_path} for augmentation. Skipping one.")
                continue

            augmented = transform(image=image)
            augmented_image = augmented['image']

            base_name, extension = os.path.splitext(base_image_name)
            new_filename = f"{base_name}_aug_{i}{extension}"
            output_path = os.path.join(output_class_path, new_filename)
            
            imwrite_unicode(output_path, augmented_image)

    print("\n--- Dataset Balancing Complete ---")
    print(f"Total classes processed: {classes_processed}")
    print(f"Total classes augmented: {classes_augmented}")
    print(f"Output dataset is ready at: '{OUTPUT_DATA_ROOT}'")

if __name__ == "__main__":
    if "path/to/your" in SOURCE_DATA_ROOT or "path/to/your" in OUTPUT_DATA_ROOT:
        print("!!! CONFIGURATION NEEDED !!!")
        print("Please edit the script and set the SOURCE_DATA_ROOT and OUTPUT_DATA_ROOT variables.")
    else:
        augment_to_target_count()
import os
from pathlib import Path
import cv2
import numpy as np
from skimage.morphology import skeletonize
from skimage.util import img_as_ubyte
from tqdm import tqdm

TARGET_SIZE = 128
EXTENSIONS_TO_PROCESS = ['*.png', '*.jpg', '*.jpeg']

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

def resize_and_pad(image: np.ndarray, target_size: int) -> np.ndarray:
    """
    Resizes an image to a target square size while preserving aspect ratio.

    The shorter dimension is padded with black pixels to center the image.

    Args:
        image (np.ndarray): The input image as a NumPy array.
        target_size (int): The target height and width of the output image.

    Returns:
        np.ndarray: The resized and padded image.
    """
    h, w = image.shape
    canvas = np.zeros((target_size, target_size), dtype=np.uint8)
    
    if h > w:
        scale = target_size / h
        new_h, new_w = target_size, int(w * scale)
    else:
        scale = target_size / w
        new_h, new_w = int(h * scale), target_size

    new_h, new_w = max(1, new_h), max(1, new_w)
    resized_img = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)

    x_offset = (target_size - new_w) // 2
    y_offset = (target_size - new_h) // 2
    
    canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized_img
    return canvas

def process_and_save_image(src_path: Path, dest_path: Path, target_size: int):
    """
    Applies the full normalization pipeline to a single image and saves it.

    This function reads an image, converts it to grayscale, binarizes and inverts it,
    applies skeletonization, resizes and pads it, and saves the result as a PNG.
    It uses methods that are safe for file paths containing special characters.

    Args:
        src_path (Path): The path to the source image.
        dest_path (Path): The path where the normalized image will be saved.
        target_size (int): The target dimension for the final square image.
    """
    try:
        with open(src_path, 'rb') as f:
            file_bytes = np.fromfile(f, dtype=np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        
        if img is None:
            print(f"Warning: Could not decode image {src_path}. Skipping.")
            return
            
        gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        binary_img = cv2.adaptiveThreshold(gray_img, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 11, 2)
        skeleton = skeletonize(binary_img > 0)
        skeleton_img = img_as_ubyte(skeleton)
        final_img = resize_and_pad(skeleton_img, target_size)

        dest_path.parent.mkdir(parents=True, exist_ok=True)
        is_success, buffer = cv2.imencode(".png", final_img)
        if not is_success:
            print(f"Warning: Could not encode image {dest_path}. Skipping.")
            return
        
        with open(dest_path, 'wb') as f:
            f.write(buffer)

    except Exception as e:
        print(f"Error processing {src_path}: {e}")

def main():
    """
    Main function to run the normalization process for the entire dataset.

    This script reads images from the 'data/processed' directory, applies a series
    of transformations (grayscale, binarization, skeletonization, resizing), and
    saves the results to the 'data/normalized' directory. It is idempotent and
    handles non-ASCII file paths.
    """
    print("--- Starting Image Normalization Script (v2 - Robust) ---")

    try:
        ROOT_DIR = find_project_root()
        PROCESSED_DIR = ROOT_DIR / 'data' / 'processed'
        NORMALIZED_DIR = ROOT_DIR / 'data' / 'normalized'
        print(f"Project Root: {ROOT_DIR}")
        print(f"Input Directory: {PROCESSED_DIR}")
        print(f"Output Directory: {NORMALIZED_DIR}")
    except FileNotFoundError as e:
        print(f"Error: {e}")
        return

    if not PROCESSED_DIR.exists():
        print(f"Error: Input directory '{PROCESSED_DIR}' not found.")
        return
            
    NORMALIZED_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\nSearching for images with extensions: {[ext.strip('*.') for ext in EXTENSIONS_TO_PROCESS]}")
    image_paths = []
    for ext in EXTENSIONS_TO_PROCESS:
        image_paths.extend(PROCESSED_DIR.glob(f'**/{ext}'))
        
    if not image_paths:
        print("No images found in the processed directory. Nothing to do.")
        return
        
    print(f"Found {len(image_paths)} total source images.")
    print(f"Normalizing to {TARGET_SIZE}x{TARGET_SIZE} and saving as .png...")

    for src_path in tqdm(image_paths, desc="Normalizing images"):
        relative_path = src_path.relative_to(PROCESSED_DIR)
        dest_path = (NORMALIZED_DIR / relative_path).with_suffix('.png')
        
        if dest_path.exists():
            continue
        
        process_and_save_image(src_path, dest_path, TARGET_SIZE)

    print("\n--- Normalization Complete! ---")
    print(f"All images have been checked and normalized into '{NORMALIZED_DIR}'.")

if __name__ == '__main__':
    main()
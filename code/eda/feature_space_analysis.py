import warnings
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from skimage.feature import hog
import mahotas
import torch
import torchvision.models as models
import torchvision.transforms as transforms
import umap
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
TARGET_SIZE = (128, 128)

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

def load_image(path: Path) -> np.ndarray:
    """
    Robustly loads an image, handling special characters in the file path.

    Args:
        path (Path): The path to the image file.

    Returns:
        np.ndarray: The loaded image as a NumPy array.

    Raises:
        FileNotFoundError: If the file does not exist.
        IOError: If the image cannot be decoded.
    """
    if not path.exists():
        raise FileNotFoundError(f"[Errno 2] No such file or directory: '{path}'")
    with open(path, 'rb') as f:
        file_bytes = np.fromfile(f, dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise IOError(f"Could not decode image at {path}")
    return img

def resize_and_pad_image(image: np.ndarray, target_size: tuple) -> np.ndarray:
    """
    Resizes an image to a target size while maintaining aspect ratio by padding.

    Args:
        image (np.ndarray): The input image.
        target_size (tuple): The target (height, width).

    Returns:
        np.ndarray: The resized and padded image.
    """
    h, w = image.shape
    th, tw = target_size
    scale = min(tw / w, th / h)
    new_w, new_h = int(w * scale), int(h * scale)
    resized_img = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.zeros(target_size, dtype=np.uint8)
    x_offset = (tw - new_w) // 2
    y_offset = (th - new_h) // 2
    canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized_img
    return canvas

def extract_hu_moments(image: np.ndarray) -> np.ndarray:
    """Extracts log-scaled Hu moments from an image."""
    moments = cv2.moments(image)
    hu_moments = cv2.HuMoments(moments)
    with np.errstate(divide='ignore', invalid='ignore'):
        log_hu = -np.sign(hu_moments) * np.log10(np.abs(hu_moments))
    log_hu[np.isinf(log_hu) | np.isnan(log_hu)] = 0
    return log_hu.flatten()

def extract_zernike_moments(image: np.ndarray, radius: int, degree: int = 8) -> np.ndarray:
    """Extracts Zernike moments from an image."""
    return mahotas.features.zernike_moments(image, radius=radius, degree=degree)

def extract_hog_features(image: np.ndarray) -> np.ndarray:
    """Extracts Histogram of Oriented Gradients (HOG) features from an image."""
    features = hog(image, orientations=8, pixels_per_cell=(16, 16),
                   cells_per_block=(1, 1), visualize=False, feature_vector=True)
    return features

def get_deep_feature_extractor():
    """Initializes and returns a pretrained ResNet-18 model for feature extraction."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} for deep feature extraction.")
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    feature_extractor = torch.nn.Sequential(*list(model.children())[:-1])
    feature_extractor.to(device)
    feature_extractor.eval()
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return feature_extractor, transform, device

def extract_deep_features(image: np.ndarray, model, transform, device) -> np.ndarray:
    """Extracts deep features from an image using a provided model."""
    img_tensor = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        features = model(img_tensor)
    return features.squeeze().cpu().numpy()

def scale_to_01_range(x: np.ndarray) -> np.ndarray:
    """Scales a 1D NumPy array to a [0, 1] range."""
    value_range = np.max(x) - np.min(x)
    if value_range == 0: return np.zeros_like(x)
    starts_from_zero = x - np.min(x)
    return starts_from_zero / value_range

def scale_image(image: np.ndarray, max_size: int) -> np.ndarray:
    """Resizes an image to a maximum size, preserving aspect ratio."""
    h, w = image.shape[:2]
    scale = max_size / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)

def compute_plot_coordinates(x: float, y: float, canvas_size: int, image_size: int):
    """Computes the top-left corner for pasting an image onto a canvas."""
    center_x = int(canvas_size * x)
    center_y = int(canvas_size * y)
    tl_x = center_x - (image_size // 2)
    tl_y = center_y - (image_size // 2)
    return tl_x, tl_y

def visualize_with_images(df: pd.DataFrame, figures_dir: Path, root_dir: Path):
    """
    Generates a t-SNE visualization using actual images as plotted points.

    Args:
        df (pd.DataFrame): DataFrame containing features and metadata.
        figures_dir (Path): Directory to save the output visualization.
        root_dir (Path): The project root directory, used to reconstruct file paths.
    """
    print("\n--- Generating Image-based t-SNE Visualization for Deep Features ---")

    feature_cols = [col for col in df.columns if 'deep_' in col]
    df_cuneiform = df[df['dataset'] == 'cuneiform_cdli']
    df_oracle = df[df['dataset'] == 'jgw_hust_obc_deciphered']
    n_samples = len(df_cuneiform)
    df_oracle_sampled = df_oracle.sample(n=n_samples, random_state=42)
    df_balanced = pd.concat([df_cuneiform, df_oracle_sampled]).reset_index(drop=True)

    features = df_balanced[feature_cols].values

    print("Running t-SNE on balanced deep features...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=30, max_iter=1000, init='pca')
    embedding = tsne.fit_transform(features)

    tx = scale_to_01_range(embedding[:, 0])
    ty = scale_to_01_range(embedding[:, 1])

    print("Performing grid-based sampling to select representative images...")
    grid_size = 25
    image_grid = {}
    for i, (x, y) in enumerate(zip(tx, ty)):
        grid_x, grid_y = int(x * grid_size), int(y * grid_size)
        if (grid_x, grid_y) not in image_grid:
            image_grid[(grid_x, grid_y)] = i
    
    sampled_indices = list(image_grid.values())
    print(f"Selected {len(sampled_indices)} images out of {len(df_balanced)} for visualization.")

    canvas_size = 3000
    image_size = 100
    border_size = 3
    canvas = np.ones((canvas_size, canvas_size, 3), dtype=np.uint8) * 18

    display_name_map = {'jgw_hust_obc_deciphered': 'Oracle Bone', 'cuneiform_cdli': 'Proto-Cuneiform'}
    color_map = {'Oracle Bone': (255, 100, 100), 'Proto-Cuneiform': (100, 100, 255)}

    for i in tqdm(sampled_indices, desc="Building image plot"):
        try:
            stale_path_str = df_balanced.loc[i, 'path']
            dataset_name = df_balanced.loc[i, 'dataset']
            label = df_balanced.loc[i, 'label']
            filename = Path(stale_path_str).name
            correct_path = root_dir / 'data' / 'processed' / dataset_name / str(label) / filename
            display_name = display_name_map[dataset_name]
            color = color_map[display_name]
            
            image = load_image(correct_path)
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            image_scaled = scale_image(image, image_size)
            
            image_bordered = cv2.copyMakeBorder(
                image_scaled, border_size, border_size, border_size, border_size,
                cv2.BORDER_CONSTANT, value=color
            )
            
            h, w, _ = image_bordered.shape
            x, y = tx[i], ty[i]
            tl_x, tl_y = compute_plot_coordinates(x, 1 - y, canvas_size, max(h, w))
            
            if tl_x >= 0 and tl_y >= 0 and tl_x + w < canvas_size and tl_y + h < canvas_size:
                canvas[tl_y:tl_y + h, tl_x:tl_x + w] = image_bordered
        except Exception as e:
            print(f"\nSkipping image due to error: {e}")

    save_path = figures_dir / 'tsne_deep_features_with_images.png'
    cv2.imwrite(str(save_path), canvas)
    print(f"\nSuccessfully saved image-based t-SNE plot to: {save_path}")

def analyze_and_visualize(df: pd.DataFrame, figures_dir: Path):
    """
    Generates and saves dimensionality reduction plots for different feature types on balanced data.

    Args:
        df (pd.DataFrame): DataFrame containing features and metadata.
        figures_dir (Path): Directory to save the output plots.
    """
    print("\n--- Generating Dimensionality Reduction Visualizations on BALANCED Data (with Clarity Fix) ---")
    
    feature_groups = {
        'Hu Moments': [col for col in df.columns if 'hu_' in col],
        'Zernike Moments': [col for col in df.columns if 'zernike_' in col],
        'HOG': [col for col in df.columns if 'hog_' in col],
        'Deep Features (ResNet18)': [col for col in df.columns if 'deep_' in col],
    }
    
    reducers = {
        'UMAP': umap.UMAP(n_components=2, random_state=42, n_neighbors=15, min_dist=0.1),
        't-SNE': TSNE(n_components=2, random_state=42, perplexity=30, max_iter=1000),
        'PCA': PCA(n_components=2, random_state=42)
    }
    
    print("Balancing datasets for visualization...")
    df_cuneiform = df[df['dataset'] == 'cuneiform_cdli']
    df_oracle = df[df['dataset'] == 'jgw_hust_obc_deciphered']
    n_samples = len(df_cuneiform)
    df_oracle_sampled = df_oracle.sample(n=n_samples, random_state=42)
    df_balanced = pd.concat([df_cuneiform, df_oracle_sampled]).reset_index(drop=True)
    
    display_name_map = {'jgw_hust_obc_deciphered': 'Oracle Bone', 'cuneiform_cdli': 'Proto-Cuneiform'}
    color_palette = {'Oracle Bone': 'blue', 'Proto-Cuneiform': 'red'}
    df_balanced['display_name'] = df_balanced['dataset'].map(display_name_map)

    for reducer_name, reducer in reducers.items():
        for group_name, feature_cols in feature_groups.items():
            print(f"Processing {group_name} with {reducer_name}...")
            
            features = df_balanced[feature_cols].values
            embedding = reducer.fit_transform(features)
            
            plot_df = pd.DataFrame(embedding, columns=[f'{reducer_name}_1', f'{reducer_name}_2'])
            plot_df['display_name'] = df_balanced['display_name']
            
            df_plot_oracle = plot_df[plot_df['display_name'] == 'Oracle Bone']
            df_plot_cuneiform = plot_df[plot_df['display_name'] == 'Proto-Cuneiform']
            
            fig, ax = plt.subplots(figsize=(12, 10))
    
            ax.scatter(
                df_plot_oracle[f'{reducer_name}_1'], df_plot_oracle[f'{reducer_name}_2'],
                c=color_palette['Oracle Bone'],
                label='Oracle Bone',
                marker='x',
                alpha=0.3,
                s=50,
                zorder=2
            )
            
            ax.scatter(
                df_plot_cuneiform[f'{reducer_name}_1'], df_plot_cuneiform[f'{reducer_name}_2'],
                c=color_palette['Proto-Cuneiform'],
                label='Proto-Cuneiform',
                marker='o',
                edgecolors='w',
                alpha=1.0,
                s=60,
                zorder=3
            )
            
            ax.set_title(f'{reducer_name} Projection of {group_name} (Balanced)', fontsize=16, color='white')
            ax.set_xlabel(f'{reducer_name} Dimension 1', fontsize=12, color='white')
            ax.set_ylabel(f'{reducer_name} Dimension 2', fontsize=12, color='white')
            
            legend = ax.legend(title='Writing System', loc='best')
            plt.setp(legend.get_texts(), color='white')
            plt.setp(legend.get_title(), color='white')
            
            ax.tick_params(axis='x', colors='white')
            ax.tick_params(axis='y', colors='white')
            for spine in ax.spines.values():
                spine.set_edgecolor('white')

            ax.set_aspect('equal', 'datalim')
            
            fig.patch.set_facecolor('black')
            ax.set_facecolor('black')

            filename_base = group_name.lower().replace(' ', '_').replace('(', '').replace(')', '')
            save_path = figures_dir / f'{reducer_name.lower()}_balanced_{filename_base}.png'
            plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='black')
            plt.close(fig)
            print(f"Saved plot: {save_path}")

def analyze_and_visualize_notbalance(df: pd.DataFrame, figures_dir: Path):
    """
    Generates and saves dimensionality reduction plots for different feature types on the full, unbalanced data.

    Args:
        df (pd.DataFrame): DataFrame containing features and metadata.
        figures_dir (Path): Directory to save the output plots.
    """
    print("\n--- Generating Dimensionality Reduction Visualizations on UNBALANCED Data (with Visibility Fix) ---")
    
    feature_groups = {
        'Hu Moments': [col for col in df.columns if 'hu_' in col],
        'Zernike Moments': [col for col in df.columns if 'zernike_' in col],
        'HOG': [col for col in df.columns if 'hog_' in col],
        'Deep Features (ResNet18)': [col for col in df.columns if 'deep_' in col],
    }
    
    reducers = {
        'UMAP': umap.UMAP(n_components=2, random_state=42, n_neighbors=15, min_dist=0.1),
        't-SNE': TSNE(n_components=2, random_state=42, perplexity=30, max_iter=1000),
        'PCA': PCA(n_components=2, random_state=42)
    }

    display_name_map = {'jgw_hust_obc_deciphered': 'Oracle Bone', 'cuneiform_cdli': 'Proto-Cuneiform'}
    color_palette = {'Oracle Bone': 'blue', 'Proto-Cuneiform': 'red'}
    
    for reducer_name, reducer in reducers.items():
        for group_name, feature_cols in feature_groups.items():
            print(f"Processing {group_name} with {reducer_name} (Unbalanced)...")
            
            features = df[feature_cols].values
            embedding = reducer.fit_transform(features)
            
            plot_df = pd.DataFrame(embedding, columns=[f'{reducer_name}_1', f'{reducer_name}_2'])
            plot_df['display_name'] = df['dataset'].map(display_name_map)
            
            df_oracle = plot_df[plot_df['display_name'] == 'Oracle Bone']
            df_cuneiform = plot_df[plot_df['display_name'] == 'Proto-Cuneiform']
            
            fig, ax = plt.subplots(figsize=(12, 10))

            ax.scatter(
                df_oracle[f'{reducer_name}_1'], df_oracle[f'{reducer_name}_2'],
                c=color_palette['Oracle Bone'], label='Oracle Bone', marker='x',
                alpha=0.2, s=50
            )
            
            ax.scatter(
                df_cuneiform[f'{reducer_name}_1'], df_cuneiform[f'{reducer_name}_2'],
                c=color_palette['Proto-Cuneiform'], label='Proto-Cuneiform', marker='o',
                edgecolors='w', alpha=0.9, s=60
            )
            
            ax.set_title(f'{reducer_name} Projection of {group_name}', fontsize=16, color='white')
            ax.set_xlabel(f'{reducer_name} Dimension 1', fontsize=12, color='white')
            ax.set_ylabel(f'{reducer_name} Dimension 2', fontsize=12, color='white')
            
            legend = ax.legend(title='Writing System', loc='best')
            plt.setp(legend.get_texts(), color='white')
            plt.setp(legend.get_title(), color='white')
            
            ax.tick_params(axis='x', colors='white')
            ax.tick_params(axis='y', colors='white')
            
            for spine in ax.spines.values():
                spine.set_edgecolor('white')
            
            ax.set_aspect('equal', 'datalim')
            fig.patch.set_facecolor('black')
            ax.set_facecolor('black')

            filename_base = group_name.lower().replace(' ', '_').replace('(', '').replace(')', '')
            save_path = figures_dir / f'{reducer_name.lower()}_unbalanced_{filename_base}.png'
            plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='black')
            plt.close(fig)
            print(f"Saved plot: {save_path}")

def main():
    """
    Main function to run the feature space analysis pipeline.

    This script extracts various handcrafted and deep features from images, caches them,
    and then generates dimensionality reduction visualizations (UMAP, t-SNE, PCA)
    to explore the structure of the feature space.
    """
    parser = argparse.ArgumentParser(description="Run Phase 2 EDA for feature space analysis.")
    parser.add_argument(
        '--image-only', 
        action='store_true',
        help="If set, skips standard visualizations and only runs the image-based t-SNE plot."
    )
    args = parser.parse_args()

    print("--- Starting Phase 2 EDA: Feature Space Analysis (v11) ---")

    try:
        ROOT_DIR = find_project_root()
        PROCESSED_DIR = ROOT_DIR / 'data' / 'processed'
        REPORTS_DIR = ROOT_DIR / 'reports'
        FIGURES_DIR = REPORTS_DIR / 'figures'
        REPORTS_DIR.mkdir(exist_ok=True)
        FIGURES_DIR.mkdir(exist_ok=True)
        FEATURES_CACHE_PATH = REPORTS_DIR / 'extracted_features.csv'
    except FileNotFoundError as e:
        print(f"Error: {e}")
        return

    if FEATURES_CACHE_PATH.exists() and not args.image_only:
        print("\n*** RECOMMENDATION ***")
        print("An existing feature cache was found. Due to previous path issues,")
        print("it's highly recommended to delete it and regenerate it.")
        response = input(f"Delete '{FEATURES_CACHE_PATH.name}' and regenerate? (y/n): ").lower()
        if response == 'y':
            FEATURES_CACHE_PATH.unlink()
            print("Cache deleted.")

    if FEATURES_CACHE_PATH.exists():
        print(f"\nFound cached features file: {FEATURES_CACHE_PATH}")
        print("Loading features from cache...")
        df = pd.read_csv(FEATURES_CACHE_PATH)
        
        if args.image_only:
            print("\n--image-only flag is set. Skipping standard visualizations.")
            visualize_with_images(df, FIGURES_DIR, ROOT_DIR)
        else:
            analyze_and_visualize(df, FIGURES_DIR)
            analyze_and_visualize_notbalance(df, FIGURES_DIR)
            visualize_with_images(df, FIGURES_DIR, ROOT_DIR)
        return

    print("\nSearching for images and extracting features (this may take a while)...")
    supported_extensions = ['.png', '.jpg', '.jpeg']
    image_paths = [p for p in PROCESSED_DIR.rglob('*') if p.suffix.lower() in supported_extensions]
    
    if not image_paths:
        print("Error: No images found in data/processed. Please run the preprocessing script.")
        return
        
    deep_model, transform, device = get_deep_feature_extractor()
    
    all_features = []
    for path in tqdm(image_paths, desc="Extracting Features"):
        try:
            img_original = load_image(path)
            img_resized = resize_and_pad_image(img_original, TARGET_SIZE)
            
            hu = extract_hu_moments(img_resized)
            zernike = extract_zernike_moments(img_resized, radius=TARGET_SIZE[0]//2 - 2)
            hog_feats = extract_hog_features(img_resized)
            deep = extract_deep_features(img_resized, deep_model, transform, device)
            
            record = {f'hu_{i}': val for i, val in enumerate(hu)}
            record.update({f'zernike_{i}': val for i, val in enumerate(zernike)})
            record.update({f'hog_{i}': val for i, val in enumerate(hog_feats)})
            record.update({f'deep_{i}': val for i, val in enumerate(deep)})
            
            record['path'] = str(path)
            record['label'] = path.parent.name
            record['dataset'] = path.parent.parent.name
            
            all_features.append(record)
        except Exception as e:
            print(f"\nError processing {path}: {e}")
        
    df = pd.DataFrame(all_features)
    df.to_csv(FEATURES_CACHE_PATH, index=False)
    print(f"\nFeatures extracted and saved to cache: {FEATURES_CACHE_PATH}")
    
    if args.image_only:
        print("\n--image-only flag is set. Skipping standard visualizations.")
        visualize_with_images(df, FIGURES_DIR, ROOT_DIR)
    else:
        analyze_and_visualize(df, FIGURES_DIR)
        analyze_and_visualize_notbalance(df, FIGURES_DIR)
        visualize_with_images(df, FIGURES_DIR, ROOT_DIR)

if __name__ == '__main__':
    main()
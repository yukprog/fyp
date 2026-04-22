import warnings
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from skan import Skeleton, summarize, skeleton_to_nx
from scipy.sparse import csgraph
from scipy.stats import entropy 
import mahotas as mh

warnings.filterwarnings("ignore", category=RuntimeWarning)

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

def skeleton_to_metrics_v6(skeleton: np.ndarray):
    """
    Computes a set of graph-based metrics from a binary skeleton image.

    Args:
        skeleton (np.ndarray): A binary image where skeleton pixels are non-zero.

    Returns:
        dict: A dictionary containing metrics such as branch count, component count,
              cycle count, endpoint count, and junction count.
    """
    skeleton_bool = skeleton.astype(bool)

    if not skeleton_bool.any():
        return {'branch_count': 0, 'component_count': 0, 'cycle_count': 0,
                'endpoint_count': 0, 'junction_count': 0}

    skel_obj = Skeleton(skeleton_bool)
    pixel_graph = skel_obj.graph
    num_pixels = pixel_graph.shape[0] - 1
    num_pixel_edges = skeleton_to_nx(skel_obj).number_of_edges()
    num_components, _ = csgraph.connected_components(pixel_graph, directed=False)
    noholes = mh.morph.close_holes(skeleton)
    cskel = np.logical_not(skeleton)
    holes = np.logical_and(cskel,noholes)
    lab, num_cycles = mh.label(holes)

    if num_pixels > 0:
        degrees = pixel_graph.sum(axis=1).A1
        endpoint_count = np.sum(degrees == 1)
        junction_count = np.sum(degrees > 2)
    else:
        endpoint_count = 0
        junction_count = 0

    summary_df = summarize(skel_obj, separator='-')
    branch_count = len(summary_df)

    return {
        'branch_count': branch_count,
        'component_count': num_components,
        'cycle_count': num_cycles,
        'endpoint_count': endpoint_count,
        'junction_count': junction_count,
    }

def calculate_kl_divergence(data1: pd.Series, data2: pd.Series, metric_name: str, n_bins=100, epsilon=1e-10):
    """
    Calculates the Kullback-Leibler (KL) divergence between two data distributions.

    Args:
        data1 (pd.Series): The first data series (distribution P).
        data2 (pd.Series): The second data series (distribution Q).
        metric_name (str): The name of the metric being compared.
        n_bins (int): The number of bins to use for creating histograms.
        epsilon (float): A small value for smoothing to avoid log(0).

    Returns:
        dict: A dictionary containing the metric name and the KL divergence scores.
    """
    min_val = min(data1.min(), data2.min())
    max_val = max(data1.max(), data2.max())
    
    bins = np.linspace(min_val, max_val, n_bins + 1)
    
    p, _ = np.histogram(data1, bins=bins, density=True)
    q, _ = np.histogram(data2, bins=bins, density=True)
    
    p /= p.sum()
    q /= q.sum()
    
    p += epsilon
    q += epsilon
    
    p /= p.sum()
    q /= q.sum()
    
    kl_pq = entropy(p, q)
    kl_qp = entropy(q, p)
    
    return {'metric': metric_name, 'KL(P||Q)': kl_pq, 'KL(Q||P)': kl_qp}

def analyze_and_visualize(df: pd.DataFrame, figures_dir: Path):
    """
    Generates statistical summaries, KL divergence scores, and visualizations from the metrics DataFrame.

    Args:
        df (pd.DataFrame): DataFrame containing the computed graph metrics for all images.
        figures_dir (Path): The directory where generated plots will be saved.
    """
    print("\n--- Generating Visualizations and Statistical Analysis ---")
    
    summary_df = df.rename(columns={'branch_count': 'stroke_count'})
    summary = summary_df.groupby('dataset').agg({
        'stroke_count': ['mean', 'std'],
        'component_count': ['mean', 'std'],
        'endpoint_count': ['mean', 'std'],
        'junction_count': ['mean', 'std'],
        'cycle_count': ['mean', 'std']
    }).round(2)
    print("\nAverage Structural Metrics per Character:")
    print(summary)

    metrics_to_plot = {
        'branch_count': 'Number of Strokes (Branches)',
        'component_count': 'Number of Disconnected Components',
        'cycle_count': 'Number of Closed Loops (Cycles)',
        'endpoint_count': 'Number of Endpoints (Degree 1)',
        'junction_count': 'Number of Junctions (Degree >2)',
    }
    
    datasets = df['dataset'].unique()
    if len(datasets) == 2:
        print("\nCalculating KL Divergence between datasets...")
        data_p = df[df['dataset'] == datasets[0]]
        data_q = df[df['dataset'] == datasets[1]]
        
        kl_results = []
        print(f"P = {datasets[0]}, Q = {datasets[1]}")
        
        for metric in metrics_to_plot.keys():
            kl_div = calculate_kl_divergence(data_p[metric], data_q[metric], metric_name=metric)
            kl_results.append(kl_div)
            
        kl_df = pd.DataFrame(kl_results).set_index('metric')
        print("\nKL Divergence Scores:")
        print(kl_df.round(4))

    sns.set_theme(style="whitegrid")
    
    for metric, title in metrics_to_plot.items():
        plt.figure(figsize=(12, 7))
        ax = sns.histplot(data=df, x=metric, hue='dataset', element="step", common_norm=False, stat="density")
        
        for i, dataset_name in enumerate(df['dataset'].unique()):
            subset = df[df['dataset'] == dataset_name]
            if subset[metric].std() > 1e-6:
                sns.kdeplot(data=subset, x=metric, color=sns.color_palette()[i], ax=ax)

        plt.title(f'Distribution of {title}', fontsize=16)
        plt.xlabel(title, fontsize=12)
        plt.ylabel('Density', fontsize=12)
        
        upper_limit = df[metric].quantile(0.99)
        plt.xlim(-0.5, upper_limit if upper_limit > 10 else df[metric].max() * 1.05 + 1)
        
        save_path = figures_dir / f'dist_{metric}.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved plot: {save_path}")
    
    print("\n--- Analysis Complete! ---")

def main():
    """
    Main function to run the entire graph analysis pipeline.

    This script performs structural graph-based analysis on skeleton images. It
    extracts metrics, caches them, and generates statistical summaries,
    KL divergence scores, and distribution plots.
    """
    print("--- Starting Graph-Based Structural Analysis (v7) ---")

    try:
        ROOT_DIR = find_project_root()
        NORMALIZED_DIR = ROOT_DIR / 'data' / 'normalized'
        REPORTS_DIR = ROOT_DIR / 'reports'
        FIGURES_DIR = REPORTS_DIR / 'figures'
        REPORTS_DIR.mkdir(exist_ok=True)
        FIGURES_DIR.mkdir(exist_ok=True)
        METRICS_CACHE_PATH = REPORTS_DIR / 'graph_metrics.csv'
    except FileNotFoundError as e:
        print(f"Error: {e}")
        return

    if METRICS_CACHE_PATH.exists():
        print(f"Found cached metrics file: {METRICS_CACHE_PATH}")
        response = input("Delete cache and re-process all images? (y/n): ").lower()
        if response != 'y':
            print("Loading metrics from cache...")
            df = pd.read_csv(METRICS_CACHE_PATH)
            analyze_and_visualize(df, FIGURES_DIR)
            return
        else:
            print("Deleting cache and re-processing...")
            METRICS_CACHE_PATH.unlink()

    print("Processing images to extract graph metrics...")
    image_paths = list(NORMALIZED_DIR.glob('**/*.png'))
    
    if not image_paths:
        print("Error: No normalized .png images found. Please run normalization script first.")
        return
        
    all_metrics = []
    for path in tqdm(image_paths, desc="Analyzing Characters"):
        try:
            with open(path, 'rb') as f:
                file_bytes = np.fromfile(f, dtype=np.uint8)
            img = cv2.imdecode(file_bytes, cv2.IMREAD_GRAYSCALE)
            
            if img is None:
                print(f"Warning: Could not decode image {path}. Skipping.")
                continue
            
            metrics = skeleton_to_metrics_v6(img)
            
            metrics['path'] = str(path)
            metrics['label'] = path.parent.name
            metrics['dataset'] = path.parent.parent.name
            
            all_metrics.append(metrics)
        except Exception as e:
            print(f"Error processing {path}: {e}")
        
    df = pd.DataFrame(all_metrics)
    
    df.to_csv(METRICS_CACHE_PATH, index=False)
    print(f"\nMetrics computed and saved to cache: {METRICS_CACHE_PATH}")
    
    analyze_and_visualize(df, FIGURES_DIR)

if __name__ == '__main__':
    main()
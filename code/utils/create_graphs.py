import cv2
import numpy as np
from skimage.morphology import skeletonize
from scipy.signal import convolve2d
from collections import deque
import torch
from torch_geometric.data import Data
from pathlib import Path
from tqdm import tqdm
import os
from scipy.spatial import cKDTree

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
    raise FileNotFoundError(f"Could not find project root containing '{marker}' folder. Please run the script from within your 'FYP' project directory.")

def find_critical_points(skeleton):
    """
    Identifies endpoints and junction points in a skeletonized image.

    Uses a 3x3 convolution kernel to count the number of neighbors for each pixel
    on the skeleton. Endpoints have 1 neighbor, while junctions have more than 2.

    Args:
        skeleton (np.ndarray): A binary skeleton image.

    Returns:
        tuple: A tuple containing (list of endpoints, list of junctions, neighbor count map).
    """
    kernel = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
    neighbor_count = convolve2d(skeleton, kernel, mode='same', boundary='fill', fillvalue=0)
    neighbor_count_on_skeleton = neighbor_count * skeleton
    endpoints = np.argwhere(neighbor_count_on_skeleton == 1)
    junctions = np.argwhere(neighbor_count_on_skeleton > 2)
    return [tuple(p) for p in endpoints], [tuple(p) for p in junctions], neighbor_count_on_skeleton

def get_tangent_angle(point, skeleton, window_size=7):
    """
    Estimates the local tangent angle at a point on the skeleton.

    It finds the two most distant skeleton pixels within a local window around the
    point and calculates the angle of the line connecting them.

    Args:
        point (tuple): The (y, x) coordinate of the point.
        skeleton (np.ndarray): The binary skeleton image.
        window_size (int): The size of the local window to consider.

    Returns:
        float: The tangent angle in radians.
    """
    y, x = point
    half = window_size // 2
    
    y_min, y_max = max(0, y - half), min(skeleton.shape[0], y + half + 1)
    x_min, x_max = max(0, x - half), min(skeleton.shape[1], x + half + 1)
    
    window = skeleton[y_min:y_max, x_min:x_max]
    
    local_points = np.argwhere(window == 1)
    
    if len(local_points) < 2:
        return 0.0

    tree = cKDTree(local_points)
    dist_matrix = tree.sparse_distance_matrix(tree, max_distance=window_size*2, output_type='dict')
    
    if not dist_matrix:
        return 0.0
        
    max_idx_pair = max(dist_matrix, key=dist_matrix.get)
    p1_local = local_points[max_idx_pair[0]]
    p2_local = local_points[max_idx_pair[1]]
    
    dy = p2_local[0] - p1_local[0]
    dx = p2_local[1] - p1_local[1]
    
    return np.arctan2(dy, dx)

def get_thickness_proxy(point, binary_image, window_size=5):
    """
    Estimates the stroke thickness at a point on the skeleton.

    It counts the number of white pixels in a small window around the point on the
    original (pre-skeletonization) binary image, providing a proxy for local thickness.

    Args:
        point (tuple): The (y, x) coordinate of the point.
        binary_image (np.ndarray): The original binary image.
        window_size (int): The size of the local window to consider.

    Returns:
        float: A normalized thickness value.
    """
    y, x = point
    half = window_size // 2
    
    y_min, y_max = max(0, y - half), min(binary_image.shape[0], y + half + 1)
    x_min, x_max = max(0, x - half), min(binary_image.shape[1], x + half + 1)
    
    window = binary_image[y_min:y_max, x_min:x_max]
    
    thickness = np.sum(window)
    return thickness / (window.size + 1e-6)

def create_graph_from_skeleton(image_path, k_neighbors=4):
    """
    Converts a single character image into a graph representation.

    The process involves:
    1. Skeletonizing the image to get a single-pixel-wide representation.
    2. Identifying critical points (endpoints and junctions) on the skeleton.
    3. Treating these critical points as nodes in the graph.
    4. Engineering features for each node (position, type, degree, curvature, angle, thickness).
    5. Creating edges by connecting each node to its k-nearest neighbors.
    6. Engineering features for each edge (normalized direction vector).
    7. Assembling and validating the final `torch_geometric.data.Data` object.

    Args:
        image_path (Path): Path to the input image file.
        k_neighbors (int): The number of nearest neighbors to connect for each node.

    Returns:
        Data or None: A PyG Data object if successful, otherwise None.
    """
    try:
        with open(image_path, 'rb') as f:
            img_bytes = f.read()
        img_np = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(img_np, cv2.IMREAD_GRAYSCALE)
    except Exception:
        return None

    if img is None:
        return None
    
    height, width = img.shape
    
    _, binary_img = cv2.threshold(img, 64, 1, cv2.THRESH_BINARY)
    
    if np.sum(binary_img) < 10:
        return None

    skeleton = skeletonize(binary_img).astype(np.uint8)

    if np.sum(skeleton) < 5:
        return None

    endpoints, junctions, neighbor_count_on_skeleton = find_critical_points(skeleton)
    
    all_critical_points = sorted(list(set(endpoints + junctions)))
    
    if len(all_critical_points) < 2:
        corners = cv2.goodFeaturesToTrack(img, maxCorners=20, qualityLevel=0.01, minDistance=5)
        if corners is not None:
            for corner in corners:
                x, y = map(int, corner.ravel())
                if skeleton[y, x] == 1:
                    all_critical_points.append((y, x))
        all_critical_points = sorted(list(set(all_critical_points)))

    if len(all_critical_points) < 2:
        return None
        
    laplacian = cv2.Laplacian(img, cv2.CV_64F)
    laplacian_norm = np.tanh(laplacian / (np.std(laplacian) + 1e-6))
    endpoint_set = set(endpoints)
    node_features = []
    
    for coord in all_critical_points:
        y, x = coord
        node_type = 0 if coord in endpoint_set else 1
        norm_y, norm_x = (y / height) * 2 - 1, (x / width) * 2 - 1
        degree = neighbor_count_on_skeleton[y, x]
        norm_degree = degree / 8.0
        curvature_proxy = laplacian_norm[y, x]
        angle = get_tangent_angle(coord, skeleton)
        tangent_sin, tangent_cos = np.sin(angle), np.cos(angle)
        thickness = get_thickness_proxy(coord, binary_img)
    
        node_features.append([
            norm_y, norm_x, node_type, norm_degree, curvature_proxy,
            tangent_sin, tangent_cos, thickness
        ])

    points_array = np.array(all_critical_points)
    num_nodes = len(points_array)

    edge_list_indices = []
    edge_attributes = []

    if num_nodes > 1:
        kdtree = cKDTree(points_array)
        k_actual = min(k_neighbors + 1, num_nodes)
        distances, indices = kdtree.query(points_array, k=k_actual)
        
        found_edge_pairs = set()

        for i in range(num_nodes):
            start_node_idx = i
            for j in range(1, k_actual):
                end_node_idx = indices[i, j]
                
                edge_pair = tuple(sorted((start_node_idx, end_node_idx)))
                
                if edge_pair not in found_edge_pairs:
                    found_edge_pairs.add(edge_pair)
                    
                    coord1 = points_array[edge_pair[0]]
                    coord2 = points_array[edge_pair[1]]

                    delta_y = (coord2[0] - coord1[0])
                    delta_x = (coord2[1] - coord1[1])
                    dist = np.sqrt(delta_y**2 + delta_x**2)
                    
                    norm_delta_y = delta_y / (dist + 1e-6)
                    norm_delta_x = delta_x / (dist + 1e-6)

                    edge_list_indices.append([edge_pair[0], edge_pair[1]])
                    edge_attributes.append([norm_delta_y, norm_delta_x])
                    
                    edge_list_indices.append([edge_pair[1], edge_pair[0]])
                    edge_attributes.append([-norm_delta_y, -norm_delta_x])

    if not edge_list_indices:
        return None

    try:
        graph_data = Data(
            x=torch.tensor(node_features, dtype=torch.float),
            edge_index=torch.tensor(edge_list_indices, dtype=torch.long).t().contiguous(),
            edge_attr=torch.tensor(edge_attributes, dtype=torch.float)
        )
        
        graph_data.validate(raise_on_error=True)

        if graph_data.num_nodes == 0 or graph_data.num_edges == 0:
            return None
            
    except Exception:
        return None

    return graph_data

if __name__ == '__main__':
    """
    Main execution block to process entire datasets of images into graphs.
    It iterates through specified dataset folders, converts each image to a graph,
    and saves the resulting PyG Data object to a corresponding output directory.
    """
    try:
        root_dir = find_project_root(marker='data')
    except FileNotFoundError as e:
        print(f"Error: {e}")
        exit(1)

    dataset_names = ["jgw_hust_obc_deciphered", "cuneiform_cdli", "unseen_classes"]

    for name in dataset_names:
        print(f"\n{'='*25} Processing Dataset: {name} {'='*25}")

        input_skeleton_dir = root_dir / "data" / "normalized" / name
        output_graph_dir = root_dir / "data" / "graph_data" / name 

        if output_graph_dir.exists():
            print(f"Deleting old graph data in: {output_graph_dir}")
            import shutil
            shutil.rmtree(output_graph_dir)
        
        if not input_skeleton_dir.exists():
            print(f"Warning: Input directory not found, skipping dataset '{name}'.")
            print(f"         Expected path: {input_skeleton_dir}")
            continue

        print(f"Input skeletons from: {input_skeleton_dir}")
        print(f"Output graphs to:     {output_graph_dir}")

        image_files = list(input_skeleton_dir.glob('**/*.png'))
        if not image_files:
            image_files.extend(list(input_skeleton_dir.glob('**/*.jpg')))
        
        if not image_files:
            print("No image files (.png or .jpg) found in the input directory. Skipping.")
            continue

        print(f"Found {len(image_files)} skeleton images to process.")

        for image_path in tqdm(image_files, desc=f"Generating Graphs for {name}"):
            relative_path = image_path.relative_to(input_skeleton_dir)
            output_path = output_graph_dir / relative_path.with_suffix('.pt')
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            graph = create_graph_from_skeleton(image_path, k_neighbors=5)
            
            if graph:
                torch.save(graph, output_path)

    print("\n" + "="*80)
    print("Graph generation complete for all specified datasets.")
    print(f"Node feature dimension (node_feature_dim): 8")
    print("  Features: [norm_y, norm_x, type, degree, curvature, sin(angle), cos(angle), thickness]")
    print(f"Edge feature dimension (edge_feature_dim): 2 ([norm_delta_y, norm_delta_x])")
    print("="*80)
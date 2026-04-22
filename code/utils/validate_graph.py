import torch
from pathlib import Path
from tqdm import tqdm
from torch_geometric.data import Data

def find_project_root(marker='reproducibility'):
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

def validate_graphs(base_data_dir):
    """
    Scans a directory for .pt graph files and validates their structural integrity and data types.

    A graph is considered invalid if it fails any of the following checks:
    1. It has zero nodes.
    2. Its `num_nodes` attribute does not match its feature matrix shape `x.shape[0]`.
    3. Its `edge_index` contains a node index that is out of bounds.
    4. The number of edges does not match the number of edge attributes.
    5. Key tensors (`x`, `edge_index`, `edge_attr`) have incorrect dtypes.

    Args:
        base_data_dir (Path or str): The base directory containing the graph data to validate.
    """
    base_path = Path(base_data_dir)
    if not base_path.exists():
        print(f"Error: Base data directory not found at '{base_path}'")
        return

    print(f"Scanning for all '.pt' files in '{base_path}'...")
    all_graph_files = list(base_path.glob('**/*.pt'))
    
    if not all_graph_files:
        print("No '.pt' files found to validate.")
        return

    print(f"Found {len(all_graph_files)} graph files. Now validating each one with ALL checks (including dtypes)...")
    
    invalid_files = []
    
    pbar = tqdm(all_graph_files, desc="Validating graphs")
    for graph_path in pbar:
        try:
            data = torch.load(graph_path, map_location='cpu', weights_only=False)
            
            if not hasattr(data, 'x') or data.x is None or data.x.dtype != torch.float32:
                invalid_files.append(f"DTYPE_ERROR: {str(graph_path)} (x.dtype is {data.x.dtype if hasattr(data, 'x') and data.x is not None else 'None'}, expected torch.float32)")
                pbar.set_postfix_str(f"FOUND DTYPE ERROR: {graph_path.name}")
                continue

            has_edges = hasattr(data, 'edge_index') and data.edge_index is not None and data.edge_index.numel() > 0
            if has_edges:
                if data.edge_index.dtype != torch.long:
                    invalid_files.append(f"DTYPE_ERROR: {str(graph_path)} (edge_index.dtype is {data.edge_index.dtype}, expected torch.long)")
                    pbar.set_postfix_str(f"FOUND DTYPE ERROR: {graph_path.name}")
                    continue

            has_edge_attrs = hasattr(data, 'edge_attr') and data.edge_attr is not None and data.edge_attr.numel() > 0
            if has_edge_attrs:
                if data.edge_attr.dtype != torch.float32:
                    invalid_files.append(f"DTYPE_ERROR: {str(graph_path)} (edge_attr.dtype is {data.edge_attr.dtype}, expected torch.float32)")
                    pbar.set_postfix_str(f"FOUND DTYPE ERROR: {graph_path.name}")
                    continue

            if not hasattr(data, 'num_nodes') or data.num_nodes == 0:
                invalid_files.append(f"ZERO_NODE_ERROR: {str(graph_path)} (Graph has no nodes)")
                pbar.set_postfix_str(f"FOUND ZERO-NODE: {graph_path.name}")
                continue

            num_nodes_attr = data.num_nodes
            num_nodes_from_x = data.x.shape[0]
            if num_nodes_attr != num_nodes_from_x:
                invalid_files.append(f"NODE_MISMATCH_ERROR: {str(graph_path)} (num_nodes={num_nodes_attr}, x.shape[0]={num_nodes_from_x})")
                pbar.set_postfix_str(f"FOUND NODE MISMATCH: {graph_path.name}")
                continue
            
            if has_edges:
                if data.edge_index.max() >= num_nodes_attr:
                    invalid_files.append(f"EDGE_INDEX_ERROR: {str(graph_path)} (max_index={data.edge_index.max()}, num_nodes={num_nodes_attr})")
                    pbar.set_postfix_str(f"FOUND INVALID EDGE: {graph_path.name}")
                    continue
            
            num_edges = data.edge_index.shape[1] if has_edges else 0
            num_edge_attrs = data.edge_attr.shape[0] if has_edge_attrs else 0

            if has_edge_attrs and (num_edges != num_edge_attrs):
                invalid_files.append(f"ATTR_MISMATCH_ERROR: {str(graph_path)} (num_edges={num_edges}, num_edge_attrs={num_edge_attrs})")
                pbar.set_postfix_str(f"FOUND ATTR MISMATCH: {graph_path.name}")
                continue

        except Exception as e:
            invalid_files.append(f"LOAD_ERROR: {str(graph_path)} (Reason: {e})")
            pbar.set_postfix_str(f"LOAD ERROR: {graph_path.name}")

    print("\n" + "="*50)
    print("Validation Complete!")
    if not invalid_files:
        print("Congratulations! All graph files are valid.")
    else:
        print(f"Found {len(invalid_files)} invalid graph files:")
        for file_path in invalid_files:
            print(f" - {file_path}")
        print("\nRecommendation: Delete these files and regenerate them using your graph creation script.")
        print("Ensure the creation script explicitly sets `edge_index` dtype to `torch.long`.")
    print("="*50)

if __name__ == '__main__':
    try:
        project_root = find_project_root(marker='data')
        graph_data_directory = project_root / "data" / "graph_data"
        validate_graphs(graph_data_directory)
    except FileNotFoundError as e:
        print(e)
import argparse
import json
import sys
from pathlib import Path
import torch
from PIL import Image
from torchvision import transforms
from code.siamese_network.modeling.model import (
    HybridSSN,
    StructuralGNN_V2,
    TrainableSymmetricCrossAttentionFusionModel
)
from torch_geometric.data import Data

try:
    """
    Dynamically adds the project root directory to the system path.
    This allows for correct module resolution when running the script from any location.
    """
    PROJECT_ROOT = Path(__file__).resolve().parents[3]
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.append(str(PROJECT_ROOT))
except IndexError:
    raise RuntimeError("Could not determine project root. Please check file structure.")

def load_and_preprocess_image(image_path, device):
    """
    Loads an image, applies the necessary transformations, and moves it to the specified device.

    Args:
        image_path (Path): The path to the image file.
        device (torch.device): The device to load the tensor onto.

    Returns:
        torch.Tensor: The preprocessed image tensor.
    """
    transform = transforms.Compose([
        transforms.Resize((105, 105)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    image = Image.open(image_path).convert('L')
    image_tensor = transform(image).unsqueeze(0)
    return image_tensor.to(device)

def load_graph_data(graph_path, device):
    """
    Loads a graph data object from a .pt file and prepares it as a batch for the model.

    Args:
        graph_path (Path): The path to the graph .pt file.
        device (torch.device): The device to load the data onto.

    Returns:
        torch_geometric.data.Batch: The graph data, batched for model input.
    """
    graph_data = torch.load(graph_path, map_location=device, weights_only=False)
    if isinstance(graph_data, Data):
        from torch_geometric.loader import DataLoader
        loader = DataLoader([graph_data], batch_size=1)
        return next(iter(loader))
    return graph_data

def build_class_mappings_from_split(data_split):
    """
    Dynamically builds class-to-index and index-to-class mappings from the 'train'
    split of a data split JSON file.

    It correctly handles the nested dictionary structure and dataset name prefixes
    to create a comprehensive class list that matches the one used during training.

    Args:
        data_split (dict): The loaded JSON data split dictionary.

    Returns:
        tuple[dict, dict]: A tuple containing (class_to_idx, idx_to_class).

    Raises:
        ValueError: If the 'train' split is missing or no classes can be extracted.
    """
    if 'train' not in data_split or not isinstance(data_split['train'], dict) or not data_split['train']:
        raise ValueError("The 'train' split is missing, not a dictionary, or empty in the JSON file.")
    
    class_names = set()
    train_data = data_split['train']

    for dataset_name, class_dict in train_data.items():
        if not isinstance(class_dict, dict):
            continue
        for class_id in class_dict.keys():
            prefixed_class_name = f"{dataset_name}_{class_id}"
            class_names.add(prefixed_class_name)
    
    if not class_names:
        raise ValueError("Could not extract any class names from the training data structure.")

    sorted_class_names = sorted(list(class_names))
    
    class_to_idx = {name: i for i, name in enumerate(sorted_class_names)}
    idx_to_class = {i: name for i, name in enumerate(sorted_class_names)}
    
    return class_to_idx, idx_to_class

def main(args):
    """
    Main function to run inference for a single query using a trained fusion model.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"STATUS:Using device: {device}", file=sys.stderr, flush=True)

    with open(args.json_path_visual, 'r') as f:
        data_split = json.load(f)
    
    try:
        class_to_idx, idx_to_class = build_class_mappings_from_split(data_split)
    except ValueError as e:
        print(f"FATAL ERROR: Could not create class mappings. Reason: {e}", file=sys.stderr, flush=True)
        sys.exit(1)

    num_classes = len(class_to_idx)
    print(f"STATUS:Dynamically loaded {num_classes} classes.", file=sys.stderr, flush=True)

    ssn_backbone = HybridSSN()
    gnn_backbone = StructuralGNN_V2(node_feature_dim=8, edge_feature_dim=2, embedding_dim=1024)

    model = TrainableSymmetricCrossAttentionFusionModel(
        ssn_model=ssn_backbone,
        gnn_model=gnn_backbone,
        num_classes=num_classes
    )
    
    print(f"STATUS:Loading trained fusion model from {args.fusion_model_path}", file=sys.stderr, flush=True)
    model.load_state_dict(torch.load(args.fusion_model_path, map_location=device))
    model.to(device)
    model.eval()

    print("STATUS:Processing query data...", file=sys.stderr, flush=True)
    query_image = load_and_preprocess_image(args.query_img_path, device)
    query_graph = load_graph_data(args.query_graph_path, device)

    print("STATUS:Running model inference...", file=sys.stderr, flush=True)
    with torch.no_grad():
        logits, _ = model(query_image, query_graph)
        probabilities = torch.softmax(logits, dim=1)
        top_scores, top_indices = torch.topk(probabilities, k=args.top_k, dim=1)

    print("\n--- Top-k Predictions ---")
    predictions = top_scores.squeeze(0).cpu().numpy()
    indices = top_indices.squeeze(0).cpu().numpy()

    for i in range(args.top_k):
        class_id = idx_to_class[indices[i]]
        score = predictions[i]
        print(f"{i+1}. Class: {class_id:<20} | Fused Score: {score:.4f}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Run inference with a trained Fusion Model.")
    parser.add_argument('--fusion_model_path', type=Path, required=True, help='Path to the trained fusion model .pth file.')
    parser.add_argument('--json_path_visual', type=Path, required=True, help='Path to the JSON file with class mappings.')
    parser.add_argument('--query_img_path', type=Path, required=True, help='Path to the query image file.')
    parser.add_argument('--query_graph_path', type=Path, required=True, help='Path to the query graph .pt file.')
    parser.add_argument('--top_k', type=int, default=5, help='Number of top predictions to return.')
    
    args = parser.parse_args()
    main(args)
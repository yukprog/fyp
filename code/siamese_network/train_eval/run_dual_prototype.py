import sys
from pathlib import Path
import torch
import argparse
from tqdm import tqdm
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
from torch_geometric.loader import DataLoader as GeoDataLoader
from torch.utils.data import DataLoader as TorchDataLoader
from code.siamese_network.modeling.model import (
    HybridSSN, PrototypicalHybridSSN,
    StructuralGNN, PrototypicalGNN,
    PrototypicalDualBranch
)
from code.siamese_network.data_handling.dataset import InferenceJsonDataset, CharacterGraphDataset
from code.siamese_network.train_eval.train_gnn import collate_multiview

def find_project_root_for_path(marker='data'):
    """
    Robustly finds the project root directory by searching upwards for a marker folder.

    Args:
        marker (str): The name of a folder that indicates the project root.

    Returns:
        Path: The path to the project root directory.

    Raises:
        FileNotFoundError: If the project root cannot be located.
    """
    current_path = Path(__file__).resolve()
    for parent in [current_path] + list(current_path.parents):
        if (parent / marker).exists() and (parent / 'code').exists():
            return parent
    raise FileNotFoundError(f"Could not find project root. Make sure it contains a '{marker}' folder.")

try:
    project_root = find_project_root_for_path()
    if str(project_root) not in sys.path:
        sys.path.append(str(project_root))
except FileNotFoundError as e:
    print(f"Error setting up path: {e}")
    sys.exit(1)

def load_and_preprocess_image(image_path, image_size):
    """
    Loads and preprocesses a single image for the visual (SSN) model.

    Args:
        image_path (str or Path): The path to the image file.
        image_size (tuple): The target size (height, width) for the image.

    Returns:
        torch.Tensor or None: The preprocessed image tensor with a batch dimension,
                              or None if the file is not found.
    """
    preprocess = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])
    try:
        img = Image.open(image_path)
        img_tensor = preprocess(img)
        return img_tensor.unsqueeze(0)
    except FileNotFoundError:
        print(f"Error: Query image not found at {image_path}")
        return None

def load_graph(graph_path):
    """
    Loads a single graph data object from a .pt file.

    Args:
        graph_path (str or Path): The path to the graph file.

    Returns:
        torch_geometric.data.Data or None: The loaded graph data object,
                                           or None if the file is not found.
    """
    try:
        graph_data = torch.load(graph_path, weights_only=False)
        return graph_data
    except FileNotFoundError:
        print(f"Error: Query graph not found at {graph_path}")
        return None

def main(args):
    """
    Main function to run inference using a fused dual-branch prototypical network.

    This function orchestrates the loading of pre-trained visual and structural models,
    builds their respective prototype galleries from the training data, and then
    classifies a single query (image and graph pair) by fusing the scores from both branches.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    print("\n--- Initializing Visual Branch (HybridSSN) ---")
    ssn_model_path = Path(args.ssn_model_path)
    if not ssn_model_path.exists():
        sys.exit(f"Error: SSN model path not found at {ssn_model_path}")
    
    trained_ssn = HybridSSN().to(device)
    trained_ssn.load_state_dict(torch.load(ssn_model_path, map_location=device))
    proto_ssn = PrototypicalHybridSSN(trained_ssn)

    ssn_train_dataset = InferenceJsonDataset(
        json_path=args.json_path_visual,
        dataset_name=args.dataset_names,
        split='train',
        image_size=(105, 105)
    )
    ssn_train_loader = TorchDataLoader(ssn_train_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)
    
    proto_ssn.create_prototype_gallery(ssn_train_loader, device)

    print("\n--- Initializing Structural Branch (GNN) ---")
    gnn_encoder_path = Path(args.gnn_encoder_path)
    if not gnn_encoder_path.exists():
        sys.exit(f"Error: GNN encoder path not found at {gnn_encoder_path}")

    trained_gnn_encoder = StructuralGNN(
        node_feature_dim=args.node_feature_dim,
        edge_feature_dim=args.edge_feature_dim,
        embedding_dim=args.embedding_dim
    ).to(device)
    trained_gnn_encoder.load_state_dict(torch.load(gnn_encoder_path, map_location=device, weights_only=False)['model_state_dict'])
    proto_gnn = PrototypicalGNN(trained_gnn_encoder)

    gnn_train_dataset = CharacterGraphDataset(
        json_path=args.json_path_structural,
        dataset_names=args.dataset_names,
        split='train',
        project_root=project_root,
        use_augmentation=False,
        class_to_idx=ssn_train_dataset.class_to_idx
    )
    gnn_train_loader = GeoDataLoader(gnn_train_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4, collate_fn=collate_multiview)

    proto_gnn.create_prototype_gallery(gnn_train_loader, device)

    try:
        dual_model = PrototypicalDualBranch(
            proto_ssn=proto_ssn,
            proto_gnn=proto_gnn,
            ssn_weight=args.fusion_weight
        )
        dual_model.set_rejection_threshold(args.rejection_threshold)

    except ValueError as e:
        sys.exit(f"Error initializing dual model: {e}")

    print(f"\nLoading query image: {args.query_img_path}")
    query_image = load_and_preprocess_image(args.query_img_path, (105, 105))
    
    print(f"Loading query graph: {args.query_graph_path}")
    query_graph = load_graph(args.query_graph_path)

    if query_image is None or query_graph is None:
        sys.exit("Could not load query data. Exiting.")

    top_predictions = dual_model(query_image, query_graph, top_k=args.top_k)

    print("\n" + "="*50)
    print("--- Fused Dual-Branch Top Predictions ---")
    print("="*50)
    
    if top_predictions[0]['class_id'] == 'Unknown':
        print(f"Prediction: UNKNOWN CLASS (Confidence score: {top_predictions[0]['score']:.4f})", file=sys.stdout)
    else:
        for i, pred in enumerate(top_predictions):
            class_id = pred['class_id']
            score = pred['score']
            print(f"{i+1}. Class: {class_id:<25} | Fused Score: {score:.4f}", file=sys.stdout)
    
    print("="*50)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Run inference with a fused dual-branch (SSN+GNN) prototypical network.")
    parser.add_argument('--ssn_model_path', type=str, required=True, help='Path to the trained HybridSSN model (.pth).')
    parser.add_argument('--gnn_encoder_path', type=str, required=True, help='Path to the trained SupCon GNN encoder (.pth).')
    parser.add_argument('--json_path_visual', type=str, required=True, help='Path to the data split JSON file.')
    parser.add_argument('--json_path_structural', type=str, required=True, help='Path to the graph split JSON file.')
    parser.add_argument('--query_img_path', type=str, required=True, help='Path to the single query image file.')
    parser.add_argument('--query_graph_path', type=str, required=True, help='Path to the corresponding single query graph file (.pt).')
    parser.add_argument('--dataset_names', type=str, nargs='+', required=True, help='Names of the datasets to use for building the gallery.')
    parser.add_argument('--node_feature_dim', type=int, default=8, help='GNN: Dimension of node features.')
    parser.add_argument('--edge_feature_dim', type=int, default=2, help='GNN: Dimension of edge features.')
    parser.add_argument('--embedding_dim', type=int, default=1024, help='GNN: Dimension of the projection head embedding.')
    parser.add_argument('--batch_size', type=int, default=256, help='Batch size for building the prototype galleries.')
    parser.add_argument('--fusion_weight', type=float, default=0.8, help='Weight for the SSN branch in the final score fusion (GNN weight will be 1 - fusion_weight).')
    parser.add_argument('--top_k', type=int, default=5, help='Number of top predictions to display.')
    parser.add_argument('--rejection_threshold', type=float, default=0.9000, help='Score threshold below which a sample is classified as "Unknown".')
    
    args = parser.parse_args()
    main(args)
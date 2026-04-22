import argparse
import json
import sys
from pathlib import Path
import joblib
import torch
from PIL import Image
from torchvision import transforms
from code.siamese_network.modeling.model import (
    HybridSSN, StructuralGNN_V2, TrainableSymmetricCrossAttentionFusionModel
)
from torch_geometric.data import Batch

try:
    """
    Dynamically adds the project root directory to the system path.
    This allows for correct module resolution when running the script from any location.
    """
    PROJECT_ROOT = Path(__file__).resolve().parents[2]
    if str(PROJECT_ROOT) not in sys.path: sys.path.append(str(PROJECT_ROOT))
except IndexError: raise RuntimeError("Could not determine project root.")

def project_single_item(args):
    """
    Projects a single query item (image and graph) into a 3D space and updates a visualization JSON file.

    This function loads a trained fusion model to generate a high-dimensional
    embedding for the query item. It then loads a pre-trained PCA model (which was
    created by `generate_3d_embedding.py`) to project this embedding into the same
    3D space as the gallery. Finally, it appends this new 3D point to an existing
    JSON file used for web visualization.

    Args:
        args (argparse.Namespace): Parsed command-line arguments.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    print("Loading main model and PCA model...")
    ssn_backbone = HybridSSN()
    gnn_backbone = StructuralGNN_V2(node_feature_dim=8, edge_feature_dim=2, embedding_dim=1024)
    model = TrainableSymmetricCrossAttentionFusionModel(
        ssn_model=ssn_backbone, gnn_model=gnn_backbone, num_classes=args.num_classes
    )
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model.to(device)
    model.eval()

    pca = joblib.load(args.pca_path)
    print("Models loaded successfully.")

    print(f"Loading query image: {args.image_path}")
    print(f"Loading query graph: {args.graph_path}")
    
    image = Image.open(args.image_path).convert('L')
    transform = transforms.Compose([
        transforms.Resize((105, 105)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    image_tensor = transform(image).unsqueeze(0).to(device)

    graph_data = torch.load(args.graph_path, map_location=device, weights_only=False)
    graph_batch = Batch.from_data_list([graph_data]).to(device)

    print("Generating embedding for the query item...")
    with torch.no_grad():
        embedding_high_dim = model(image_tensor, graph_batch, return_embedding=True)

    print("Projecting embedding to 3D...")
    embedding_3d = pca.transform(embedding_high_dim.cpu().numpy())

    query_point = {
        "x": float(embedding_3d[0, 0]),
        "y": float(embedding_3d[0, 1]),
        "z": float(embedding_3d[0, 2]),
        "label": "Query Character",
        "type": "query"
    }
    print(f"Generated query point: {query_point}")

    print(f"Appending query point to {args.embeddings_json_path}")
    with open(args.embeddings_json_path, 'r') as f:
        all_points = json.load(f)

    all_points = [p for p in all_points if p.get("type") != "query"]
    
    all_points.append(query_point)

    with open(args.embeddings_json_path, 'w') as f:
        json.dump(all_points, f, indent=2)

    print("\nSuccess! The query point has been added to the embeddings file.")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Project a single query item and add it to the embeddings JSON.")
    parser.add_argument('--model_path', type=Path, required=True, help='Path to the trained fusion model .pth file.')
    parser.add_argument('--pca_path', type=Path, required=True, help='Path to the saved pca_model.pkl file.')
    parser.add_argument('--image_path', type=Path, required=True, help='Path to the single query image file.')
    parser.add_argument('--graph_path', type=Path, required=True, help='Path to the single query graph .pt file.')
    parser.add_argument('--embeddings_json_path', type=Path, required=True, help='Path to the embeddings.json file to modify.')
    parser.add_argument('--num_classes', type=int, required=True, help='Number of classes the model was trained with.')
    
    args = parser.parse_args()
    project_single_item(args)
import sys
from pathlib import Path
import torch
from torch_geometric.loader import DataLoader
from torch_geometric.data import Batch, Data
import argparse
import random
from tqdm import tqdm
import torch.nn.functional as F
from code.siamese_network.modeling.model import StructuralGNN 
from code.siamese_network.data_handling.dataset import CharacterGraphDataset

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

class EvaluationTripletDataset(torch.utils.data.Dataset):
    """
    A dataset that serves a pre-generated, fixed list of triplets.

    This ensures that every evaluation run uses the exact same set of triplets,
    making results comparable. It uses a dictionary of pre-loaded graph objects
    to significantly speed up data loading during evaluation.

    Args:
        triplets (list): A list of (anchor_path, positive_path, negative_path) tuples.
        graph_file_to_obj (dict): A dictionary mapping file paths to pre-loaded graph objects.
    """
    def __init__(self, triplets, graph_file_to_obj):
        self.triplets = triplets
        self.graph_file_to_obj = graph_file_to_obj

    def __len__(self):
        return len(self.triplets)

    def __getitem__(self, idx):
        anchor_path, positive_path, negative_path = self.triplets[idx]
        
        try:
            anchor_graph = self.graph_file_to_obj[anchor_path]
            positive_graph = self.graph_file_to_obj[positive_path]
            negative_graph = self.graph_file_to_obj[negative_path]
            return anchor_graph, positive_graph, negative_graph
        except KeyError as e:
            print(f"Error finding pre-loaded graph for triplet at index {idx}: {e}")
            return None

def collate_fn_filter_none(batch):
    """
    A collate function that filters out None values before batching.

    This handles cases where a triplet might fail to load. It then manually
    collates the anchor, positive, and negative graphs into separate batches.

    Args:
        batch (list): A list of (anchor, positive, negative) graph tuples.

    Returns:
        tuple: A tuple of (anchor_batch, positive_batch, negative_batch).
    """
    batch = [b for b in batch if b is not None]
    if not batch:
        return None, None, None
    
    anchors, positives, negatives = zip(*batch)
    
    anchor_batch = Batch.from_data_list(list(anchors))
    positive_batch = Batch.from_data_list(list(positives))
    negative_batch = Batch.from_data_list(list(negatives))
    
    return anchor_batch, positive_batch, negative_batch

def create_evaluation_triplets(dataset, num_triplets):
    """
    Generates a fixed list of random triplets for evaluation from a dataset.

    Args:
        dataset (CharacterGraphDataset): The dataset to sample from.
        num_triplets (int): The number of triplets to generate.

    Returns:
        list: A list of (anchor_path, positive_path, negative_path) tuples.
    """
    print(f"Generating {num_triplets} triplets for evaluation...")
    triplets = []
    class_names = list(dataset.files_by_class.keys())
    
    if len(class_names) < 2:
        raise ValueError("Need at least 2 classes to generate negative pairs for evaluation.")

    for _ in tqdm(range(num_triplets), desc="Creating evaluation triplets"):
        anchor_class, negative_class = random.sample(class_names, 2)
        
        positive_options = dataset.files_by_class[anchor_class]
        if len(positive_options) > 1:
            anchor_path, positive_path = random.sample(positive_options, 2)
        else:
            anchor_path = positive_path = positive_options[0]

        negative_path = random.choice(dataset.files_by_class[negative_class])
        
        triplets.append((anchor_path, positive_path, negative_path))
        
    return triplets

@torch.no_grad()
def evaluate(model, loader, device):
    """
    Performs triplet-based evaluation on a test set.

    It calculates the "triplet accuracy," defined as the percentage of triplets
    where the distance between the anchor and positive is smaller than the
    distance between the anchor and negative.

    Args:
        model (nn.Module): The trained GNN model.
        loader (DataLoader): The DataLoader for the evaluation set.
        device (torch.device): The device to run evaluation on.

    Returns:
        float: The final triplet accuracy.
    """
    model.eval()
    correct_predictions = 0
    total_predictions = 0
    
    pbar = tqdm(loader, desc="Evaluating", leave=False)
    for anchor_batch, positive_batch, negative_batch in pbar:
        if anchor_batch is None or anchor_batch.num_graphs == 0:
            continue
        
        anchor_batch = anchor_batch.to(device)
        positive_batch = positive_batch.to(device)
        negative_batch = negative_batch.to(device)
        
        anchor_emb = model(anchor_batch)
        positive_emb = model(positive_batch)
        negative_emb = model(negative_batch)
        
        dist_pos = F.pairwise_distance(anchor_emb, positive_emb)
        dist_neg = F.pairwise_distance(anchor_emb, negative_emb)
        
        correct_in_batch = torch.sum(dist_pos < dist_neg).item()
        
        correct_predictions += correct_in_batch
        total_predictions += anchor_batch.num_graphs
        
        if total_predictions > 0:
            current_acc = 100 * correct_predictions / total_predictions
            pbar.set_postfix(accuracy=f"{current_acc:.2f}%")
            
    if total_predictions == 0:
        print("Warning: No data was processed during evaluation.")
        return 0.0

    final_accuracy = 100 * correct_predictions / total_predictions
    return final_accuracy

def main(args):
    """
    Main function to orchestrate the GNN evaluation process.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    random.seed(42)

    print("\n--- Loading Training Data from JSON ---")
    test_dataset = CharacterGraphDataset(
        json_path=args.json_path,
        dataset_names=args.test_dataset_names,
        split='test',
        project_root=project_root
    )
    
    if len(test_dataset) == 0:
        print("Test dataset is empty. Cannot perform evaluation. Exiting.")
        return

    print("Pre-loading all graph objects into memory for faster evaluation...")
    graph_file_to_obj = {
        file_path: torch.load(file_path, map_location='cpu', weights_only=False) 
        for file_path, _ in tqdm(test_dataset.graph_files, desc="Loading graphs")
    }

    evaluation_triplets = create_evaluation_triplets(test_dataset, args.num_triplets)
    eval_triplet_dataset = EvaluationTripletDataset(evaluation_triplets, graph_file_to_obj)
    
    num_workers = 0 if sys.platform == "win32" else 4
    test_loader = DataLoader(eval_triplet_dataset, batch_size=args.batch_size, shuffle=False, num_workers=num_workers, collate_fn=collate_fn_filter_none)

    model = StructuralGNN(
        node_feature_dim=args.node_feature_dim,
        edge_feature_dim=args.edge_feature_dim,
        embedding_dim=args.embedding_dim
    ).to(device)
    
    model_path = Path(args.model_path)
    if not model_path.exists():
        print(f"Error: Model path does not exist: {model_path}")
        sys.exit(1)

    print(f"Loading trained model weights from: {model_path}")
    model.load_state_dict(torch.load(model_path, map_location=device))

    print("\n" + "="*50)
    print("Starting Evaluation...")
    accuracy = evaluate(model, test_loader, device)
    print("="*50 + "\n")
    
    print(f"Evaluation Complete!")
    print(f"Triplet Accuracy on the test set ({args.num_triplets} triplets): {accuracy:.2f}%")
    print("="*50)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Evaluate a trained Siamese GNN encoder.")
    parser.add_argument('--model_path', type=str, required=True,
                        help='Path to the saved model encoder state_dict (.pth file).')
    parser.add_argument('--test_dataset_names', type=str, nargs='+', required=True, 
                        help='One or more names of the TEST dataset folders in data/graph_data.')
    parser.add_argument('--node_feature_dim', type=int, default=3, 
                        help='Dimension of node features. Must match the trained model.')
    parser.add_argument('--edge_feature_dim', type=int, default=2, 
                        help='Dimension of edge features. Must match the trained model.')
    parser.add_argument('--embedding_dim', type=int, default=256, 
                        help='Dimension of the final graph embedding vector. Must match the trained model.')
    parser.add_argument('--num_triplets', type=int, default=10000, 
                        help='Number of triplets to generate for the evaluation.')
    parser.add_argument('--batch_size', type=int, default=128, 
                        help='Batch size for evaluation.')
    parser.add_argument('--json_path', type=str, required=True, help='Path to the graph split JSON file.')
    args = parser.parse_args()
    main(args)
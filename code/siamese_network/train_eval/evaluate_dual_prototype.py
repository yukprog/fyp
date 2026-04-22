import sys
from pathlib import Path
import torch
import argparse
from tqdm import tqdm
import numpy as np
import random
from collections import defaultdict
from torch.utils.data import DataLoader as TorchDataLoader
from torch_geometric.data import Batch
from code.siamese_network.modeling.model import HybridSSN, StructuralGNN
from code.siamese_network.data_handling.dataset import DualBranchTestDataset, InferenceJsonDataset, CharacterGraphDataset
import torch.nn.functional as F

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

def prepare_data_for_few_shot(dataset: DualBranchTestDataset):
    """
    Organizes a dataset into a dictionary mapping each class index to a list of its samples.

    Args:
        dataset (DualBranchTestDataset): The combined dataset to process.

    Returns:
        defaultdict: A dictionary where keys are class indices and values are lists of sample items.
    """
    class_to_samples = defaultdict(list)
    for item in dataset.aligned_items:
        class_idx = item['class_idx']
        if class_idx != -1:
            class_to_samples[class_idx].append(item)
    return class_to_samples

def get_embeddings(samples, ssn_model, gnn_model, visual_transform, device):
    """
    Extracts visual (SSN) and structural (GNN) embeddings for a list of samples.

    Args:
        samples (list): A list of sample items from the dataset.
        ssn_model (nn.Module): The trained visual model.
        gnn_model (nn.Module): The trained structural model.
        visual_transform (callable): The transformation to apply to images.
        device (torch.device): The device to run inference on.

    Returns:
        tuple[torch.Tensor, torch.Tensor] or tuple[None, None]: A tuple of (ssn_embeddings, gnn_embeddings),
                                                               or (None, None) if no samples are provided.
    """
    if not samples:
        return None, None

    images, graphs = [], []
    for sample in samples:
        try:
            img = torch.load(sample['image_path'])
            images.append(img)
            graph = torch.load(sample['graph_path'], weights_only=False)
            graphs.append(graph)
        except Exception:
            from PIL import Image
            img = Image.open(sample['image_path']).convert('L')
            images.append(visual_transform(img))
            graph = torch.load(sample['graph_path'], weights_only=False)
            graphs.append(graph)

    image_batch = torch.stack(images).to(device)
    graph_batch = Batch.from_data_list(graphs).to(device)

    with torch.no_grad():
        ssn_embeddings = ssn_model.forward_one(image_batch)
        gnn_embeddings = gnn_model(graph_batch, mode='embedding')
    
    return ssn_embeddings, gnn_embeddings

def run_n_way_k_shot_evaluation(k_shots, n_way, num_episodes, ssn_model, gnn_model, train_data, test_data, fusion_weight, device):
    """
    Performs N-way K-shot evaluation for a dual-branch model.

    For each episode, it samples N classes, creates K-shot support sets to build
    prototypes for both visual and structural branches, and then classifies query
    samples by fusing the similarity scores from both branches.

    Args:
        k_shots (list[int]): A list of K values to evaluate (e.g., [1, 5, 10]).
        n_way (int): The number of classes per episode.
        num_episodes (int): The number of episodes to run for averaging results.
        ssn_model (nn.Module): The trained visual model.
        gnn_model (nn.Module): The trained structural model.
        train_data (dict): A map of class indices to training samples.
        test_data (dict): A map of class indices to test samples.
        fusion_weight (float): The weight for the SSN branch in the final score fusion.
        device (torch.device): The device to run on.
    """
    visual_transform = InferenceJsonDataset(json_path=project_root / 'reproducibility/data_split.json', dataset_name='jgw_hust_obc_deciphered', split='train').transform

    for k in k_shots:
        print("\n" + "="*70)
        print(f"--- Evaluating: {n_way}-Way {k}-Shot ---")
        print("="*70)
        
        episode_accuracies = []
        
        valid_classes = [
            c for c, s in train_data.items() 
            if len(s) >= k and c in test_data and len(test_data[c]) > 0
        ]
        if len(valid_classes) < n_way:
            print(f"Error: Not enough valid classes ({len(valid_classes)}) for {n_way}-way evaluation. Need at least {n_way}.")
            continue

        for episode in tqdm(range(num_episodes), desc=f"Running {k}-shot episodes"):
            episode_classes = random.sample(valid_classes, n_way)
            
            support_samples = []
            query_samples = []
            
            for class_idx in episode_classes:
                support_for_class = random.sample(train_data[class_idx], k)
                support_samples.extend(support_for_class)
                query_samples.extend(test_data[class_idx])

            if not query_samples:
                continue

            support_ssn_emb, support_gnn_emb = get_embeddings(support_samples, ssn_model, gnn_model, visual_transform, device)
            
            ssn_prototypes = torch.stack([support_ssn_emb[i*k:(i+1)*k].mean(dim=0) for i in range(n_way)])
            gnn_prototypes = torch.stack([support_gnn_emb[i*k:(i+1)*k].mean(dim=0) for i in range(n_way)])
            
            query_ssn_emb, query_gnn_emb = get_embeddings(query_samples, ssn_model, gnn_model, visual_transform, device)
            query_labels = [s['class_idx'] for s in query_samples]
            
            ssn_scores = F.linear(query_ssn_emb, ssn_prototypes)
            gnn_scores = F.linear(query_gnn_emb, gnn_prototypes)
            
            fused_scores = (fusion_weight * ssn_scores) + ((1 - fusion_weight) * gnn_scores)
            
            _, pred_indices = torch.max(fused_scores, dim=1)
            
            predicted_class_indices = torch.tensor([episode_classes[i] for i in pred_indices]).cpu()
            
            correct_predictions = (predicted_class_indices == torch.tensor(query_labels)).sum().item()
            episode_accuracy = correct_predictions / len(query_labels)
            episode_accuracies.append(episode_accuracy)

        mean_accuracy = np.mean(episode_accuracies) * 100
        std_dev = np.std(episode_accuracies) * 100
        
        print(f"\nResults for {n_way}-Way {k}-Shot ({num_episodes} episodes):")
        print(f"  Average Accuracy: {mean_accuracy:.2f}% ± {std_dev:.2f}%")

def main(args):
    """
    Main function to orchestrate the N-way K-shot evaluation of a dual-branch model.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    print("\n--- Loading Visual Branch Encoder (HybridSSN) ---")
    ssn_model = HybridSSN().to(device)
    ssn_model.load_state_dict(torch.load(args.ssn_model_path, map_location=device))
    ssn_model.eval()

    print("\n--- Loading Structural Branch Encoder (GNN) ---")
    gnn_model = StructuralGNN(node_feature_dim=args.node_feature_dim, edge_feature_dim=args.edge_feature_dim, embedding_dim=args.embedding_dim).to(device)
    gnn_model.load_state_dict(torch.load(args.gnn_encoder_path, map_location=device, weights_only=False)['model_state_dict'])
    gnn_model.eval()

    print("\n--- Loading and Preparing Datasets for Few-Shot Evaluation ---")
    
    master_train_dataset = InferenceJsonDataset(json_path=args.json_path_visual, dataset_name=args.dataset_names, split='train')
    class_to_idx = master_train_dataset.class_to_idx

    visual_train_set = InferenceJsonDataset(json_path=args.json_path_visual, dataset_name=args.dataset_names, split='train', class_to_idx=class_to_idx)
    structural_train_set = CharacterGraphDataset(json_path=args.json_path_structural, dataset_names=args.dataset_names, split='train', project_root=project_root, class_to_idx=class_to_idx)
    combined_train_dataset = DualBranchTestDataset(visual_train_set, structural_train_set)
    train_data_map = prepare_data_for_few_shot(combined_train_dataset)
    print(f"Prepared {len(train_data_map)} classes from the training set.")

    visual_test_set = InferenceJsonDataset(json_path=args.json_path_visual, dataset_name=args.dataset_names, split='test', class_to_idx=class_to_idx)
    structural_test_set = CharacterGraphDataset(json_path=args.json_path_structural, dataset_names=args.dataset_names, split='test', project_root=project_root, class_to_idx=class_to_idx)
    combined_test_dataset = DualBranchTestDataset(visual_test_set, structural_test_set)
    test_data_map = prepare_data_for_few_shot(combined_test_dataset)
    print(f"Prepared {len(test_data_map)} classes from the test set.")

    run_n_way_k_shot_evaluation(
        k_shots=args.k_shot,
        n_way=args.n_way,
        num_episodes=args.num_episodes,
        ssn_model=ssn_model,
        gnn_model=gnn_model,
        train_data=train_data_map,
        test_data=test_data_map,
        fusion_weight=args.fusion_weight,
        device=device
    )

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Evaluate a dual-branch model using N-way K-shot methodology.")
    parser.add_argument('--ssn_model_path', type=str, required=True, help='Path to the trained HybridSSN model (.pth).')
    parser.add_argument('--gnn_encoder_path', type=str, required=True, help='Path to the trained SupCon GNN encoder (.pth).')
    parser.add_argument('--json_path_visual', type=str, required=True, help='Path to the data split JSON file.')
    parser.add_argument('--json_path_structural', type=str, required=True, help='Path to the graph split JSON file.')
    parser.add_argument('--dataset_names', type=str, nargs='+', required=True, help='Names of the datasets to use.')
    parser.add_argument('--node_feature_dim', type=int, default=8, help='GNN: Dimension of node features.')
    parser.add_argument('--edge_feature_dim', type=int, default=2, help='GNN: Dimension of edge features.')
    parser.add_argument('--embedding_dim', type=int, default=1024, help='GNN: Dimension of the projection head embedding.')
    parser.add_argument('--fusion_weight', type=float, default=0.8, help='Weight for the SSN branch in the final score fusion.')
    parser.add_argument('--k_shot', type=int, nargs='+', default=[1, 5, 10], help='List of K values for K-shot evaluation.')
    parser.add_argument('--n_way', type=int, default=20, help='N-way classification for each episode.')
    parser.add_argument('--num_episodes', type=int, default=500, help='Number of episodes to run for averaging results.')
    parser.add_argument('--batch_size', type=int, default=128, help='(Not used in this script) Batch size for building galleries.')

    args = parser.parse_args()
    main(args)
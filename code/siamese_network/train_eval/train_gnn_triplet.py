import sys
from pathlib import Path
import random
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
from torch_geometric.data import Batch
import argparse
import os
from tqdm import tqdm
import torch.nn.functional as F
import time
from code.siamese_network.modeling.model import SiameseStructuralGNN, TripletLoss
from code.siamese_network.data_handling.dataset import CharacterGraphDataset, GraphAugmentation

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

class TripletGraphDataset(Dataset):
    """
    A dataset wrapper that generates a triplet of graphs (anchor, positive, negative)
    for each item requested. It acts as a triplet sampler on top of a base graph dataset.

    Args:
        base_dataset (CharacterGraphDataset): The underlying dataset containing all graph files.
        use_augmentation (bool): Flag to determine if graph augmentation should be applied.
    """
    def __init__(self, base_dataset: CharacterGraphDataset, use_augmentation: bool):
        self.base_dataset = base_dataset
        self.use_augmentation = use_augmentation
        self.augmentation = self.base_dataset.augmentation if use_augmentation else None
        self.graph_files = self.base_dataset.graph_files
        self.files_by_class = self.base_dataset.files_by_class
        self.class_to_idx = self.base_dataset.class_to_idx
        self.class_list_usable = [c_idx for c_idx, files in self.files_by_class.items() if len(files) > 1]
        if not self.class_list_usable:
            raise ValueError("Cannot create triplets: No classes have more than one sample.")

    def __len__(self):
        return len(self.graph_files)

    def __getitem__(self, idx):
        try:
            anchor_path, anchor_class_name = self.graph_files[idx]
            anchor_class_idx = self.class_to_idx[anchor_class_name]

            if anchor_class_idx not in self.class_list_usable:
                anchor_class_idx = random.choice(self.class_list_usable)
                anchor_path = random.choice(self.files_by_class[anchor_class_idx])

            positive_path = anchor_path
            if len(self.files_by_class[anchor_class_idx]) > 1:
                while positive_path == anchor_path:
                    positive_path = random.choice(self.files_by_class[anchor_class_idx])
            else:
                positive_path = self.files_by_class[anchor_class_idx][0]

            negative_class_idx = random.choice([c_idx for c_idx in self.class_list_usable if c_idx != anchor_class_idx])
            negative_path = random.choice(self.files_by_class[negative_class_idx])

            anchor_graph = torch.load(anchor_path, weights_only=False)
            anchor_graph.validate(raise_on_error=True)
            positive_graph = torch.load(positive_path, weights_only=False)
            positive_graph.validate(raise_on_error=True)
            negative_graph = torch.load(negative_path, weights_only=False)
            negative_graph.validate(raise_on_error=True)

            if self.augmentation:
                anchor_graph = self.augmentation(anchor_graph)
                positive_graph = self.augmentation(positive_graph)
                negative_graph = self.augmentation(negative_graph)
            
            return anchor_graph, positive_graph, negative_graph

        except Exception as e:
            print(e)
            return None, None, None

def collate_triplets(batch):
    """
    Custom collate function for the TripletGraphDataset.

    It filters out any `None` samples (which may occur due to loading errors)
    and then uses `torch_geometric.data.Batch` to collate the anchor, positive,
    and negative graphs into three separate batches.

    Args:
        batch (list): A list of (anchor, positive, negative) graph tuples.

    Returns:
        tuple: A tuple containing (anchor_batch, positive_batch, negative_batch).
    """
    batch = [triplet for triplet in batch if all(g is not None for g in triplet)]
    if not batch:
        return None, None, None

    anchors, positives, negatives = zip(*batch)
    
    anchor_batch = Batch.from_data_list(list(anchors))
    positive_batch = Batch.from_data_list(list(positives))
    negative_batch = Batch.from_data_list(list(negatives))
    
    return anchor_batch, positive_batch, negative_batch

def train_one_epoch(model, loader, loss_fn, optimizer, device, mining_strategy='random', margin=1.0):
    """
    Performs a single training epoch for a triplet-based GNN model.

    Args:
        model (nn.Module): The Siamese GNN model.
        loader (DataLoader): The training data loader.
        loss_fn (nn.Module): The triplet loss function.
        optimizer (optim.Optimizer): The optimizer.
        device (torch.device): The device to train on.
        mining_strategy (str): The triplet mining strategy ('random', 'hardest', 'semi-hard').
        margin (float): The margin used for semi-hard mining.

    Returns:
        float: The average training loss for the epoch.
    """
    model.train()
    total_loss = 0

    desc = f"Training ({mining_strategy.capitalize()} Mining)"
    pbar = tqdm(loader, desc=desc, leave=False)

    for anchors, positives, negatives in pbar:
        if anchors is None: continue 
        
        anchors, positives, negatives = anchors.to(device), positives.to(device), negatives.to(device)
        
        optimizer.zero_grad()
        
        anchor_emb, positive_emb, negative_emb = model(anchors, positives, negatives)
        
        if not (anchor_emb.size(0) == positive_emb.size(0) == negative_emb.size(0)):
             continue

        final_negative_emb = negative_emb

        if mining_strategy == 'hardest':
            with torch.no_grad():
                dist_matrix = torch.cdist(anchor_emb, negative_emb, p=2)
                hard_neg_indices = torch.argmin(dist_matrix, dim=1)
            final_negative_emb = negative_emb[hard_neg_indices]

        elif mining_strategy == 'semi-hard':
            with torch.no_grad():
                dist_pos = F.pairwise_distance(anchor_emb, positive_emb, p=2)
                dist_matrix = torch.cdist(anchor_emb, negative_emb, p=2)
                mask_semi_hard = (dist_matrix > dist_pos.unsqueeze(1)) & \
                                 (dist_matrix < dist_pos.unsqueeze(1) + margin)
                has_semi_hard = mask_semi_hard.any(dim=1)
                dist_matrix_masked = dist_matrix.clone()
                dist_matrix_masked[~mask_semi_hard] = float('inf')
                semi_hard_indices = torch.argmin(dist_matrix_masked, dim=1)
                hardest_indices = torch.argmin(dist_matrix, dim=1)
                final_neg_indices = torch.where(has_semi_hard, semi_hard_indices, hardest_indices)
            final_negative_emb = negative_emb[final_neg_indices]

        loss = loss_fn(anchor_emb, positive_emb, final_negative_emb)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        pbar.set_postfix(loss=f"{loss.item():.4f}")
        
    return total_loss / len(loader) if len(loader) > 0 else 0

@torch.no_grad()
def validate_one_epoch(model, loader, device):
    """
    Performs a single validation epoch.

    Calculates the triplet accuracy, which is the percentage of triplets where
    the anchor-positive distance is smaller than the anchor-negative distance.

    Args:
        model (nn.Module): The Siamese GNN model.
        loader (DataLoader): The validation data loader.
        device (torch.device): The device to run validation on.

    Returns:
        float: The validation triplet accuracy for the epoch.
    """
    model.eval()
    correct_predictions = 0
    total_predictions = 0
    
    pbar = tqdm(loader, desc="Validating", leave=False)
    for anchors, positives, negatives in pbar:
        if anchors is None: continue

        anchors, positives, negatives = anchors.to(device), positives.to(device), negatives.to(device)
        anchor_emb, positive_emb, negative_emb = model(anchors, positives, negatives)
        
        if not (anchor_emb.size(0) == positive_emb.size(0) == negative_emb.size(0)):
             continue

        dist_pos = F.pairwise_distance(anchor_emb, positive_emb)
        dist_neg = F.pairwise_distance(anchor_emb, negative_emb)
        
        correct_in_batch = torch.sum(dist_pos < dist_neg).item()
        
        correct_predictions += correct_in_batch
        total_predictions += anchors.num_graphs
        
        if total_predictions > 0:
            current_acc = 100 * correct_predictions / total_predictions
            pbar.set_postfix(accuracy=f"{current_acc:.2f}%")
            
    if total_predictions == 0:
        return 0.0
    return 100 * correct_predictions / total_predictions

def main(args):
    """
    Main function to run the GNN triplet training and validation process.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    root_dir = project_root
    datasets_str = '_'.join(sorted(args.dataset_names))
    save_dir_name = f"siamese_gnn_{datasets_str}"
    save_dir = root_dir / "models" / save_dir_name
    os.makedirs(save_dir, exist_ok=True)
    
    print(f"Loading graph data from datasets: {args.dataset_names}")
    print(f"Models will be saved to: {save_dir}")

    print("\n--- Loading Base Training Data ---")
    base_train_dataset = CharacterGraphDataset(
        json_path=args.json_path,
        dataset_names=args.dataset_names,
        split='train',
        project_root=project_root,
        use_augmentation=args.use_augmentation 
    )
    
    train_dataset = TripletGraphDataset(base_train_dataset, use_augmentation=args.use_augmentation)

    val_loader = None
    if args.do_validation:
        print("\n--- Loading Base Validation Data ---")
        base_val_dataset = CharacterGraphDataset(
            json_path=args.json_path,
            dataset_names=args.dataset_names,
            split='val',
            project_root=project_root,
            class_to_idx=base_train_dataset.class_to_idx,
            use_augmentation=False
        )
        val_dataset = TripletGraphDataset(base_val_dataset, use_augmentation=False)

    if len(train_dataset) == 0 or (args.do_validation and len(val_dataset) == 0):
        print("Error: Training or validation dataset is empty. Cannot proceed.")
        return

    num_workers = 0 if sys.platform == "win32" else 4
    print("\n--- Creating DataLoaders ---")
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=num_workers, collate_fn=collate_triplets, drop_last=True)
    
    if args.do_validation:
        val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=num_workers, collate_fn=collate_triplets)

    print(f"\nTraining dataset will provide ~{len(train_loader)} batches per epoch.")
    if args.do_validation:
        print(f"Validation dataset will provide ~{len(val_loader)} batches per epoch.")

    print("\nInstantiating SiameseStructuralGNN model for Triplet Loss...")
    model = SiameseStructuralGNN(
        node_feature_dim=args.node_feature_dim,
        edge_feature_dim=args.edge_feature_dim,
        embedding_dim=args.embedding_dim
    ).to(device)
    
    if args.load_encoder_path:
        encoder_path = Path(args.load_encoder_path)
        if encoder_path.exists():
            print(f"\nLoading pre-trained encoder weights from: {encoder_path}")
            state_dict = torch.load(encoder_path, map_location=device)
            model.encoder.load_state_dict(state_dict)
            print("Encoder weights loaded successfully.")
        else:
            print(f"Warning: Specified encoder path does not exist: {encoder_path}. Starting from scratch.")

    loss_fn = TripletLoss(margin=args.margin)
    
    print(f"Using AdamW optimizer with differential LRs. Base LR: {args.lr}, Weight Decay: {args.weight_decay}")
    optimizer = optim.AdamW([
        {'params': model.encoder.conv1.parameters(), 'lr': args.lr / 20},
        {'params': model.encoder.conv2.parameters(), 'lr': args.lr / 10},
        {'params': model.encoder.attn1.parameters(), 'lr': args.lr / 2},
        {'params': model.encoder.representation_head.parameters(), 'lr': args.lr},
        {'params': model.encoder.projection_head.parameters(), 'lr': args.lr},
    ], lr=args.lr, weight_decay=args.weight_decay)

    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-7)
    
    print("\n" + "="*50)
    print("Starting Training...")
    print(f"Epochs: {args.epochs}, Batch Size: {args.batch_size}, Base Learning Rate: {args.lr}, Margin: {args.margin}")
    print(f"Mining Strategy: {args.mining_strategy}, Augmentation: {args.use_augmentation}")
    print("="*50 + "\n")
    
    best_val_acc = -1.0
    for epoch in range(1, args.epochs + 1):
        avg_loss = train_one_epoch(model, loader=train_loader, loss_fn=loss_fn, optimizer=optimizer, device=device, mining_strategy=args.mining_strategy, margin=args.margin)
        
        print(f"Epoch {epoch}/{args.epochs} | Average Training Loss: {avg_loss:.4f}", end="")
        
        if args.do_validation and val_loader:
            val_acc = validate_one_epoch(model, val_loader, device=device)
            print(f" | Validation Triplet Accuracy: {val_acc:.2f}%")
            
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                save_path = save_dir / "encoder_best_triplet_v5.pth"
                torch.save(model.encoder.state_dict(), save_path)
                print(f"  -> New best validation accuracy! Saved model encoder to {save_path}")
        else:
            print()

        scheduler.step()
        
        if args.save_every_epoch:
            save_path = save_dir / f"encoder_epoch_{epoch}.pth"
            torch.save(model.encoder.state_dict(), save_path)
            print(f"  -> Saved model for epoch {epoch} to {save_path}")

    print("\nTraining Complete!")
    if args.do_validation:
        print(f"Best Validation Triplet Accuracy achieved: {best_val_acc:.2f}%")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train a Siamese GNN with Triplet Loss.")
    parser.add_argument('--node_feature_dim', type=int, default=8, help='Dimension of node features.')
    parser.add_argument('--edge_feature_dim', type=int, default=2, help='Dimension of edge features.')
    parser.add_argument('--embedding_dim', type=int, default=1024, help='Dimension of the final graph embedding.')
    parser.add_argument('--epochs', type=int, default=100, help='Number of training epochs.')
    parser.add_argument('--batch_size', type=int, default=84, help='Number of triplets per batch.')
    parser.add_argument('--lr', type=float, default=0.0005, help='Base learning rate for the optimizer.')
    parser.add_argument('--weight_decay', type=float, default=1e-4, help='Weight decay for the optimizer.')
    parser.add_argument('--margin', type=float, default=1.0, help='Margin for the TripletLoss.')
    parser.add_argument('--seed', type=int, default=42, help='Random seed.')
    parser.add_argument('--mining_strategy', type=str, default='semi-hard', choices=['random', 'hardest', 'semi-hard'], help="Triplet mining strategy.")
    parser.add_argument('--use_augmentation', action='store_true', help='If set, enables graph augmentations during training.')
    parser.add_argument('--do_validation', action='store_true', help='Perform validation after each epoch.')
    parser.add_argument('--json_path', type=str, required=True, help='Path to the graph split JSON file.')
    parser.add_argument('--dataset_names', type=str, nargs='+', required=True, help='Names of the datasets to use from the JSON file.')
    parser.add_argument('--save_every_epoch', action='store_true', help='Save the model at the end of every epoch.')
    parser.add_argument('--load_encoder_path', type=str, default=None, help='Path to a saved encoder state_dict to resume training.')

    args = parser.parse_args()
    main(args)
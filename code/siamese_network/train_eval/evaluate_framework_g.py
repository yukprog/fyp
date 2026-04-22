import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch_geometric.data import Batch
from tqdm import tqdm
import json
from pathlib import Path
import random
from collections import defaultdict
from itertools import chain
from sklearn.metrics import classification_report, accuracy_score
from code.siamese_network.modeling.model import StructuralGNN, StructuralGNN_V2, ProxyAnchorLoss
from code.siamese_network.data_handling.dataset import CharacterGraphDataset

def collate_graph_pairs(batch):
    """
    Custom collate function to handle pairs of graphs for Siamese evaluation.

    It filters `None` values and collates the graphs and labels into separate
    tensors and batches.

    Args:
        batch (list): A list of (graph1, graph2, label, path1, path2) tuples.

    Returns:
        tuple: A tuple containing batched graphs, labels, and paths.
    """
    batch = [item for item in batch if item is not None]
    if not batch:
        return None, None, None, None, None

    graphs1, graphs2, labels, paths1, paths2 = zip(*batch)
    
    batch1 = Batch.from_data_list(graphs1)
    batch2 = Batch.from_data_list(graphs2)
    labels_tensor = torch.tensor(labels, dtype=torch.float32)
    
    return batch1, batch2, labels_tensor, list(paths1), list(paths2)

class SiameseGraphDataset(Dataset):
    """
    A dataset that generates pairs of graphs for metric learning evaluation.

    It creates an equal number of positive (same class) and negative (different class)
    pairs from an underlying `CharacterGraphDataset`.

    Args:
        json_path (str): Path to the JSON file with data splits.
        dataset_names (list[str]): List of dataset names to load.
        split (str): The data split to use ('train', 'val', or 'test').
        project_root (Path): The project root directory.
    """
    def __init__(self, json_path, dataset_names, split, project_root):
        self.split = split
        base_dataset = CharacterGraphDataset(
            json_path=json_path,
            dataset_names=dataset_names,
            split=split,
            project_root=project_root
        )
        self.class_to_files = base_dataset.files_by_class
        self.class_list = list(self.class_to_files.keys())
        
        print(f"Generating pairs for '{split}' split...")
        self.pairs = self._generate_pairs()
        self.epoch_length = len(self.pairs)
        print(f"Generated {self.epoch_length} pairs.")

    def _generate_pairs(self):
        pairs = []
        for class_id, files in self.class_to_files.items():
            if len(files) > 1:
                for i in range(len(files)):
                    path1 = files[i]
                    path2 = files[(i + 1) % len(files)]
                    pairs.append((path1, path2, 1.0))
        
        num_positive = len(pairs)
        
        all_files_flat = list(chain.from_iterable(self.class_to_files.values()))
        file_to_class = {f: c for c, files in self.class_to_files.items() for f in files}
        
        generated_negatives = 0
        max_attempts = num_positive * 5
        attempts = 0
        while generated_negatives < num_positive and attempts < max_attempts:
            path1, path2 = random.sample(all_files_flat, 2)
            if file_to_class.get(path1) != file_to_class.get(path2):
                pairs.append((path1, path2, 0.0))
                generated_negatives += 1
            attempts += 1
            
        random.shuffle(pairs)
        return pairs

    def __len__(self):
        return self.epoch_length

    def __getitem__(self, index):
        path1, path2, label = self.pairs[index]
        try:
            graph1 = torch.load(path1, weights_only=False)
            graph2 = torch.load(path2, weights_only=False)
            if graph1.num_nodes == 0 or graph2.num_nodes == 0:
                return None
            return graph1, graph2, label, path1, path2
        except Exception:
            return None

class GNNEvaluatorBase:
    """
    A base class for evaluating GNN models.

    It handles model instantiation and provides a common structure for different
    evaluation paradigms.

    Args:
        config (dict): A configuration dictionary with all necessary parameters.
    """
    def __init__(self, config):
        self.config = config
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = None
        
        self.output_dir = Path(self.config["output"]["report_save_path"]).parent
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self._setup_model()
        self.model.to(self.device)
        self.model.eval()

    def _setup_model(self):
        """Instantiates the GNN model based on the configuration."""
        model_cfg = self.config['model']
        if model_cfg['architecture'] == 'StructuralGNN':
            self.model = StructuralGNN(
                node_feature_dim=model_cfg['node_feature_dim'],
                edge_feature_dim=model_cfg['edge_feature_dim'],
                embedding_dim=model_cfg['embedding_dim']
            )
        elif model_cfg['architecture'] == 'StructuralGNN_V2':
            self.model = StructuralGNN_V2(
                node_feature_dim=model_cfg['node_feature_dim'],
                edge_feature_dim=model_cfg['edge_feature_dim'],
                embedding_dim=model_cfg['embedding_dim']
            )
        else:
            raise ValueError(f"Unsupported GNN architecture: {model_cfg['architecture']}")
        
        print(f"Instantiated {model_cfg['architecture']} on device {self.device}")

    def run(self):
        """Abstract method to be implemented by subclasses to run the evaluation."""
        raise NotImplementedError

class SiameseGNNEvaluator(GNNEvaluatorBase):
    """
    An evaluator for GNNs trained with metric learning paradigms like Triplet Loss
    or Supervised Contrastive Loss.
    """
    
    def _setup_model(self):
        super()._setup_model()
        try:
            self.model.load_state_dict(torch.load(self.config["output"]["model_save_path"], map_location=self.device))
            print(f"Successfully loaded model weights from {self.config['output']['model_save_path']}")
        except Exception as e:
            print(f"Error loading weights: {e}")
            print("Attempting to load from a checkpoint dictionary with key 'model_state_dict'...")
            try:
                checkpoint = torch.load(self.config["output"]["model_save_path"], map_location=self.device)
                self.model.load_state_dict(checkpoint['model_state_dict'])
                print("Successfully loaded weights from checkpoint dictionary.")
            except Exception as e2:
                raise RuntimeError(f"Failed to load weights. Initial error: {e}. Second error: {e2}")

    def _get_distance_and_label(self, batch):
        graph1, graph2, labels, paths1, paths2 = batch
        if graph1 is None: return None, None, None, None
        
        graph1, graph2 = graph1.to(self.device), graph2.to(self.device)
        
        output1 = self.model(graph1)
        output2 = self.model(graph2)
        
        distances = F.pairwise_distance(output1, output2)
        return distances, labels, paths1, paths2

    def _determine_best_threshold(self):
        print("Determining best distance threshold on the validation set...")
        val_dataset = SiameseGraphDataset(
            json_path=self.config["data"]["json_path"],
            split='val',
            dataset_names=self.config["data"]["dataset_name"],
            project_root=self.config["data"]["project_root"]
        )
        val_loader = DataLoader(val_dataset, batch_size=self.config["training"]["batch_size"], collate_fn=collate_graph_pairs)

        all_distances, all_labels = [], []
        with torch.no_grad():
            for data in tqdm(val_loader, desc="Threshold Finding", leave=False):
                distances, labels, _, _ = self._get_distance_and_label(data)
                if distances is None: continue
                all_distances.append(distances.cpu())
                all_labels.append(labels.cpu())
        
        all_distances = torch.cat(all_distances)
        all_labels = torch.cat(all_labels)

        best_accuracy, best_threshold = 0.0, 0.0
        for threshold in torch.linspace(0.0, 2.0, 201):
            predicted_labels = (all_distances < threshold).float()
            accuracy = (predicted_labels == all_labels).sum().item() / len(all_labels)
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_threshold = threshold.item()
        
        print(f"Best threshold found: {best_threshold:.4f} (Accuracy on val set: {best_accuracy*100:.2f}%)")
        return best_threshold

    def run(self):
        """
        Runs the full evaluation process: find the best threshold on the validation
        set, then apply it to the test set to calculate performance metrics and
        generate an error report.
        """
        best_threshold = self._determine_best_threshold()

        print("\nEvaluating GNN on the test set...")
        test_dataset = SiameseGraphDataset(
            json_path=self.config["data"]["json_path"],
            split='test',
            dataset_names=self.config["data"]["dataset_name"],
            project_root=self.config["data"]["project_root"]
        )
        test_loader = DataLoader(test_dataset, batch_size=self.config["training"]["batch_size"], collate_fn=collate_graph_pairs)
        
        false_positives, false_negatives = [], []
        true_positives, true_negatives = 0, 0
        
        with torch.no_grad():
            for data in tqdm(test_loader, desc="Testing"):
                distances, labels, paths1, paths2 = self._get_distance_and_label(data)
                if distances is None: continue

                for i in range(len(distances)):
                    dist, label, p1, p2 = distances[i].item(), labels[i].item(), paths1[i], paths2[i]
                    prediction = 1.0 if dist < best_threshold else 0.0
                    entry = {"graph1_path": p1, "graph2_path": p2, "label": label, "distance": f"{dist:.4f}", "threshold": f"{best_threshold:.4f}"}

                    if prediction == 1.0 and label == 0.0: false_positives.append(entry)
                    elif prediction == 0.0 and label == 1.0: false_negatives.append(entry)
                    elif prediction == 1.0 and label == 1.0: true_positives += 1
                    elif prediction == 0.0 and label == 0.0: true_negatives += 1

        total = true_positives + true_negatives + len(false_positives) + len(false_negatives)
        accuracy = (true_positives + true_negatives) / total if total > 0 else 0
        precision = true_positives / (true_positives + len(false_positives)) if (true_positives + len(false_positives)) > 0 else 0
        recall = true_positives / (true_positives + len(false_negatives)) if (true_positives + len(false_negatives)) > 0 else 0
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

        report = {
            "model_info": self.config['model'],
            "performance_summary": {
                "accuracy": f"{accuracy*100:.2f}%", "precision": f"{precision:.4f}", "recall": f"{recall:.4f}",
                "f1_score": f"{f1_score:.4f}", "true_positives": true_positives, "true_negatives": true_negatives,
                "false_positives": len(false_positives), "false_negatives": len(false_negatives),
            },
            "false_positives_sample": false_positives[:100],
            "false_negatives_sample": false_negatives[:100],
        }
        
        report_path = self.config["output"]["report_save_path"]
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=4)
            
        print("\n--- GNN Evaluation Finished ---")
        print(json.dumps(report["performance_summary"], indent=4))
        print(f"\nFull error analysis report saved to: {report_path}")

class ProxyGNNEvaluator(GNNEvaluatorBase):
    """
    An evaluator for GNNs trained with Proxy-Anchor Loss.

    This evaluator treats the task as a standard classification problem, where each
    graph is classified by finding its closest proxy in the embedding space.
    """
    
    def _setup_model(self):
        super()._setup_model()
        model_cfg = self.config['model']
        self.loss_func = ProxyAnchorLoss(
            num_classes=model_cfg['num_classes'],
            embedding_dim=model_cfg['embedding_dim'],
            margin=model_cfg['proxy_margin'],
            alpha=model_cfg['proxy_alpha']
        ).to(self.device)
        
        print(f"Loading checkpoint from {self.config['output']['model_save_path']}")
        checkpoint = torch.load(self.config["output"]["model_save_path"], map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.loss_func.load_state_dict(checkpoint['loss_func_state_dict'])
        print("Successfully loaded model and proxy weights.")

    def run(self):
        """
        Runs the classification evaluation and generates a standard classification report.
        """
        print("\nEvaluating ProxyGNN on the test set (classification mode)...")
        train_dataset = CharacterGraphDataset(
            json_path=self.config["data"]["json_path"], split='train',
            dataset_names=self.config["data"]["dataset_name"], project_root=self.config["data"]["project_root"]
        )
        class_to_idx = train_dataset.class_to_idx

        test_dataset = CharacterGraphDataset(
            json_path=self.config["data"]["json_path"], split='test',
            dataset_names=self.config["data"]["dataset_name"], project_root=self.config["data"]["project_root"],
            class_to_idx=class_to_idx
        )
        test_loader = DataLoader(test_dataset, batch_size=self.config["training"]["batch_size"], shuffle=False)

        all_preds, all_labels = [], []
        proxies_norm = F.normalize(self.loss_func.proxies, p=2, dim=1)

        with torch.no_grad():
            for batch in tqdm(test_loader, desc="Testing ProxyGNN"):
                if batch is None: continue
                batch = batch.to(self.device)
                
                embeddings = self.model(batch)
                labels = batch.y
                
                cos_sim = F.linear(embeddings, proxies_norm)
                preds = torch.argmax(cos_sim, dim=1)
                
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        present_labels = sorted(list(set(all_labels)))
        target_names = [train_dataset.class_names[i] for i in present_labels]

        accuracy = accuracy_score(all_labels, all_preds)
        report_str = classification_report(
            all_labels, all_preds, labels=present_labels, target_names=target_names, zero_division=0, digits=3
        )
        
        print("\n--- ProxyGNN Evaluation Finished ---")
        print(f"Overall Test Accuracy: {accuracy * 100:.2f}%\n")
        print("Classification Report:")
        print(report_str)

        report_dict = classification_report(
            all_labels, all_preds, labels=present_labels, target_names=target_names, zero_division=0, output_dict=True
        )
        report_dict['model_info'] = self.config['model']
        
        report_path = self.config["output"]["report_save_path"]
        with open(report_path, 'w') as f:
            json.dump(report_dict, f, indent=4)
        print(f"\nFull classification report saved to: {report_path}")
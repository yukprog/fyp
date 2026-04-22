import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import json
from pathlib import Path
from code.siamese_network.modeling.model import (
    SiameseNetwork, 
    SiameseSimilarityNetwork, 
    TripletMSBNetwork,
    PretrainedSiameseCNN,
    HybridSSN
)
from code.siamese_network.data_handling.dataset import SiameseJsonDataset

class BaseEvaluator:
    """
    A base class for evaluating Siamese-style models on a test set.

    This framework first determines an optimal decision threshold on a validation set
    to maximize accuracy. It then applies this threshold to the test set to
    calculate performance metrics (accuracy, precision, recall, F1) and generate
    a report of misclassified samples.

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
        """
        Abstract method to be implemented by subclasses.
        This method should instantiate the correct model and load its trained weights.
        """
        raise NotImplementedError

    def _get_metric_and_label(self, batch):
        """
        Abstract method to be implemented by subclasses.
        This method should process a batch of data and return the raw metric
        (e.g., a distance or a similarity score) and the ground truth labels.
        """
        raise NotImplementedError

    def _determine_best_threshold(self):
        """
        Finds the optimal classification threshold by maximizing accuracy on the validation set.

        This prevents data leakage from the test set into the decision-making process.
        It handles both similarity-based and distance-based metrics.

        Returns:
            tuple[float, bool]: A tuple containing the best threshold and a boolean
                                indicating if the metric is similarity-based.
        """
        print("Determining best threshold on the validation set...")
        val_dataset = SiameseJsonDataset(
            json_path=self.config["data"]["json_path"],
            split='val',
            dataset_name=self.config["data"]["dataset_name"],
            image_size=self.config["data"]["img_size"],
            mode='pair'
        )
        val_loader = DataLoader(val_dataset, batch_size=self.config["training"]["batch_size"] * 2, shuffle=False)

        all_metrics = []
        all_labels = []
        with torch.no_grad():
            for data in tqdm(val_loader, desc="Threshold Finding", leave=False):
                metrics, labels, _, _ = self._get_metric_and_label(data)
                if metrics is None: continue
                all_metrics.append(metrics.cpu())
                all_labels.append(labels.cpu())
        
        all_metrics = torch.cat(all_metrics)
        all_labels = torch.cat(all_labels)

        best_accuracy = 0.0
        best_threshold = 0.0

        is_similarity_metric = self.config['model_name'] in ['ssn', 'hybrid_ssn']
        
        threshold_range = torch.linspace(0.0, 1.0, 101) if is_similarity_metric else torch.linspace(0.0, 2.0, 201)

        for threshold in threshold_range:
            if is_similarity_metric:
                predicted_labels = (all_metrics > threshold).float()
            else:
                predicted_labels = (all_metrics < threshold).float()
            
            accuracy = (predicted_labels == all_labels).sum().item() / len(all_labels)
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_threshold = threshold.item()
        
        print(f"Best threshold found: {best_threshold:.4f} (Accuracy on val set: {best_accuracy*100:.2f}%)")
        return best_threshold, is_similarity_metric

    def run(self):
        """
        The main execution method that orchestrates the entire evaluation process.
        """
        best_threshold, is_similarity_metric = self._determine_best_threshold()

        print("\nEvaluating on the test set...")
        test_dataset = SiameseJsonDataset(
            json_path=self.config["data"]["json_path"],
            split='test',
            dataset_name=self.config["data"]["dataset_name"],
            image_size=self.config["data"]["img_size"],
            mode='pair'
        )
        test_loader = DataLoader(test_dataset, batch_size=self.config["training"]["batch_size"] * 2, shuffle=False)
        
        false_positives = []
        false_negatives = []
        true_positives = 0
        true_negatives = 0
        
        with torch.no_grad():
            for data in tqdm(test_loader, desc="Testing"):
                metrics, labels, paths1, paths2 = self._get_metric_and_label(data)
                if metrics is None: continue

                for i in range(len(metrics)):
                    metric = metrics[i].item()
                    label = labels[i].item()
                    path1 = paths1[i]
                    path2 = paths2[i]

                    if is_similarity_metric:
                        prediction = 1.0 if metric > best_threshold else 0.0
                    else:
                        prediction = 1.0 if metric < best_threshold else 0.0

                    entry = {"img1_path": path1, "img2_path": path2, "label": label, "model_metric": f"{metric:.4f}", "threshold": f"{best_threshold:.4f}"}

                    if prediction == 1.0 and label == 0.0:
                        false_positives.append(entry)
                    elif prediction == 0.0 and label == 1.0:
                        false_negatives.append(entry)
                    elif prediction == 1.0 and label == 1.0:
                        true_positives += 1
                    elif prediction == 0.0 and label == 0.0:
                        true_negatives += 1

        total = true_positives + true_negatives + len(false_positives) + len(false_negatives)
        accuracy = (true_positives + true_negatives) / total if total > 0 else 0
        precision = true_positives / (true_positives + len(false_positives)) if (true_positives + len(false_positives)) > 0 else 0
        recall = true_positives / (true_positives + len(false_negatives)) if (true_positives + len(false_negatives)) > 0 else 0
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

        report = {
            "model_name": self.config['model_name'],
            "performance_summary": {
                "accuracy": f"{accuracy*100:.2f}%",
                "precision": f"{precision:.4f}",
                "recall": f"{recall:.4f}",
                "f1_score": f"{f1_score:.4f}",
                "true_positives": true_positives,
                "true_negatives": true_negatives,
                "false_positives": len(false_positives),
                "false_negatives": len(false_negatives),
            },
            "false_positives_sample": false_positives[:100],
            "false_negatives_sample": false_negatives[:100],
        }
        
        report_path = self.config["output"]["report_save_path"]
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=4)
            
        print("\n--- Evaluation Finished ---")
        print(json.dumps(report["performance_summary"], indent=4))
        print(f"\nFull error analysis report saved to: {report_path}")

class SSNEvaluator(BaseEvaluator):
    """
    A concrete evaluator for SSN-style models (e.g., `SiameseSimilarityNetwork`,
    `HybridSSN`) that output a direct similarity score.
    """
    def _setup_model(self):
        model_name = self.config['model_name']
        if model_name == 'ssn':
            self.model = SiameseSimilarityNetwork()
        elif model_name == 'hybrid_ssn':
            self.model = HybridSSN()
        else:
            raise ValueError(f"Unsupported model for SSNEvaluator: {model_name}")
        
        self.model.load_state_dict(torch.load(self.config["output"]["model_save_path"], map_location=self.device))

    def _get_metric_and_label(self, batch):
        img1, img2, labels, paths1, paths2 = batch
        if labels[0] == -1: return None, None, None, None
        img1, img2 = img1.to(self.device), img2.to(self.device)
        
        similarity_scores = self.model(img1, img2)
        return similarity_scores, labels, paths1, paths2

class MetricLearningEvaluator(BaseEvaluator):
    """
    A concrete evaluator for models trained with metric learning losses (Triplet,
    Contrastive), which output embeddings that are compared using a distance metric.
    """
    def _setup_model(self):
        model_name = self.config['model_name']
        if model_name == 'msb_triplet':
            self.model = TripletMSBNetwork()
        elif model_name == 'cnn_triplet' or model_name == 'cnn_contrastive':
            self.model = SiameseNetwork()
        elif model_name == 'resnet_triplet' or model_name == 'resnet_contrastive':
            self.model = PretrainedSiameseCNN()
        else:
            raise ValueError(f"Unsupported model for MetricLearningEvaluator: {model_name}")
            
        self.model.load_state_dict(torch.load(self.config["output"]["model_save_path"], map_location=self.device))

    def _get_metric_and_label(self, batch):
        img1, img2, labels, paths1, paths2 = batch
        if labels[0] == -1: return None, None, None, None
        img1, img2 = img1.to(self.device), img2.to(self.device)
        
        output1, output2 = self.model(img1, img2)
        distances = F.pairwise_distance(output1, output2)
        return distances, labels, paths1, paths2
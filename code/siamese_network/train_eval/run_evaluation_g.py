import argparse
from pathlib import Path
import sys
import torch
from code.siamese_network.train_eval.evaluate_framework_g import SiameseGNNEvaluator, ProxyGNNEvaluator

def find_project_root(marker='code'):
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
    script_path = Path(__file__).resolve()
    search_paths = [current_path] + list(current_path.parents) + [script_path.parent] + list(script_path.parents)
    
    for parent in search_paths:
        if (parent / marker).exists():
            if str(parent) not in sys.path:
                sys.path.append(str(parent))
            return parent
            
    raise FileNotFoundError(f"Could not find project root containing '{marker}' folder from CWD: {current_path} or script path: {script_path}.")

try:
    PROJECT_ROOT = find_project_root()
except FileNotFoundError as e:
    print(e)
    sys.exit(1)

def get_config(args):
    """
    Builds a configuration dictionary from command-line arguments.

    This function centralizes all parameters for the evaluation, making the
    process explicit, reproducible, and easy to manage from the command line.

    Args:
        args (argparse.Namespace): The parsed command-line arguments.

    Returns:
        dict: A nested dictionary containing all configuration parameters.
    """
    config = {
        "paradigm": args.paradigm,
        "data": {
            "json_path": PROJECT_ROOT / "reproducibility" / "graph_split.json",
            "dataset_name": ["jgw_hust_obc_deciphered", "cuneiform_cdli"],
            "project_root": PROJECT_ROOT,
        },
        "model": {
            "architecture": args.architecture,
            "node_feature_dim": args.node_feature_dim,
            "edge_feature_dim": args.edge_feature_dim,
            "embedding_dim": args.embedding_dim,
        },
        "training": {
            "batch_size": args.batch_size,
        },
        "output": {
            "model_save_path": args.model_weights,
            "report_save_path": args.report_path,
        }
    }
    
    if args.paradigm == 'proxy':
        config['model']['num_classes'] = args.num_classes
        config['model']['proxy_margin'] = args.proxy_margin
        config['model']['proxy_alpha'] = args.proxy_alpha

    Path(args.report_path).parent.mkdir(parents=True, exist_ok=True)
    
    return config

if __name__ == "__main__":
    """
    This script serves as the main entry point for evaluating trained Graph Neural Network
    models. It supports two evaluation paradigms: 'siamese' for metric learning models
    (e.g., trained with Triplet or SupCon loss) and 'proxy' for models trained with
    Proxy-Anchor loss.
    """
    parser = argparse.ArgumentParser(description="Evaluate a trained GNN model for character similarity.")
    parser.add_argument('--model_weights', type=str, required=True, help="Path to the trained GNN model weights (.pth file).")
    parser.add_argument('--report_path', type=str, required=True, help="Path to save the output JSON evaluation report.")
    parser.add_argument('--paradigm', type=str, required=True, choices=['siamese', 'proxy'], help="Evaluation paradigm: 'siamese' for metric learning (triplet, supcon), 'proxy' for proxy-anchor.")
    parser.add_argument('--architecture', type=str, default='StructuralGNN_V2', choices=['StructuralGNN', 'StructuralGNN_V2'], help="The GNN architecture used for training.")
    parser.add_argument('--embedding_dim', type=int, default=1024, help="Embedding dimension of the model.")
    parser.add_argument('--node_feature_dim', type=int, default=8, help="Dimension of node features.")
    parser.add_argument('--edge_feature_dim', type=int, default=2, help="Dimension of edge features.")
    parser.add_argument('--batch_size', type=int, default=64, help="Batch size for evaluation.")
    parser.add_argument('--num_classes', type=int, help="[PROXY-ONLY] Number of classes used during training.")
    parser.add_argument('--proxy_margin', type=float, default=0.5, help="[PROXY-ONLY] Margin used in ProxyAnchorLoss.")
    parser.add_argument('--proxy_alpha', type=int, default=32, help="[PROXY-ONLY] Alpha scaling factor used in ProxyAnchorLoss.")

    args = parser.parse_args()

    if args.paradigm == 'proxy' and not args.num_classes:
        parser.error("--num_classes is required when paradigm is 'proxy'.")

    config = get_config(args)

    if args.paradigm == 'siamese':
        print("--- Initializing Siamese GNN Evaluator ---")
        evaluator = SiameseGNNEvaluator(config)
    elif args.paradigm == 'proxy':
        print("--- Initializing Proxy GNN Evaluator ---")
        evaluator = ProxyGNNEvaluator(config)
    else:
        raise ValueError(f"Evaluator for the selected paradigm '{args.paradigm}' is not implemented.")

    evaluator.run()
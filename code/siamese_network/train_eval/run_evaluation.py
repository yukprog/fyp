import argparse
from pathlib import Path
from code.siamese_network.train_eval.evaluate_framework import SSNEvaluator, MetricLearningEvaluator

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
    for parent in [current_path] + list(current_path.parents):
        if (parent / marker).exists():
            return parent
    raise FileNotFoundError(f"Could not find project root containing '{marker}' folder.")

def get_config(model_choice):
    """
    Generates and returns the configuration dictionary for a given model choice,
    adapted for evaluation purposes.

    Args:
        model_choice (str): The name of the model experiment to configure.

    Returns:
        dict: A dictionary containing all necessary configuration parameters for evaluation.
    """
    root = find_project_root()
    if model_choice in ['cnn_triplet', 'resnet_triplet', 'cnn_contrastive', 'resnet_contrastive']:
        folder_name = model_choice.split("_")[0]
    else:
        folder_name = model_choice
    config = {
        "exp_name": model_choice,
        "model_name": model_choice,
        "data": {
            "json_path": root / "reproducibility" / "data_split.json",
            "dataset_name": ["jgw_hust_obc_deciphered", "cuneiform_cdli"],
            "img_size": (105, 105)
        },
        "output": {
            "model_save_path": root / "models" / f"{folder_name}" /f"{model_choice}_model.pth",
            "report_save_path": root / "output" / f"{model_choice}_evaluation_report.json"
        }
    }

    if model_choice in ['ssn', 'hybrid_ssn']:
        config['training'] = {"batch_size": 32}
    elif model_choice in ['msb_triplet', 'cnn_triplet', 'resnet_triplet', 'cnn_contrastive', 'resnet_contrastive']:
        config['training'] = {"batch_size": 32}
        if 'resnet' in model_choice:
            config['data']['img_size'] = (224, 224)
    else:
        raise ValueError(f"Invalid model choice: {model_choice}")

    return config

if __name__ == "__main__":
    """
    This script serves as the main entry point for evaluating various trained
    Siamese network models. It uses a command-line argument to select a model,
    retrieves its configuration, and launches the appropriate evaluator to
    generate a performance report.
    """
    parser = argparse.ArgumentParser(description="Evaluate a trained Siamese Network model.")
    parser.add_argument(
        '--model', 
        type=str, 
        required=True, 
        choices=[
            'ssn', 'hybrid_ssn', 'msb_triplet', 'cnn_triplet', 'resnet_triplet',
            'cnn_contrastive', 'resnet_contrastive'
        ],
        help="The model architecture to evaluate."
    )
    args = parser.parse_args()

    config = get_config(args.model)

    if args.model in ['ssn', 'hybrid_ssn']:
        evaluator = SSNEvaluator(config)
    elif args.model in ['msb_triplet', 'cnn_triplet', 'resnet_triplet', 'cnn_contrastive', 'resnet_contrastive']:
        evaluator = MetricLearningEvaluator(config)
    else:
        raise ValueError("Evaluator for the selected model is not implemented.")

    evaluator.run()
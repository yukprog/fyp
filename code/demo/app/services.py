# code/demo/app/services.py
import base64
import io
import json
import re
import subprocess
from pathlib import Path
from PIL import Image
import shutil

from code.demo.util.converi import convert_image_to_graph

class ImageProcessingError(Exception):
    """Custom exception for errors during image processing."""
    pass

class PredictionScriptError(Exception):
    """Custom exception for errors that occur when running the prediction subprocess."""
    pass

def process_and_save_image(image_data_url: str, save_path: Path) -> None:
    """
    Decodes a base64 image data URL, converts it to grayscale, and saves it to a specified path.

    Args:
        image_data_url (str): The base64 encoded image data URL (e.g., "data:image/png;base64,...").
        save_path (Path): The file path where the processed grayscale image will be saved.

    Raises:
        ImageProcessingError: If any error occurs during decoding, processing, or saving the image.
    """
    try:
        header, encoded = image_data_url.split(",", 1)
        image_data = base64.b64decode(encoded)
        image = Image.open(io.BytesIO(image_data))
        if image.mode == 'RGBA':
            background = Image.new("RGB", image.size, (255, 255, 255))
            background.paste(image, mask=image.split()[3])
            grayscale_image = background.convert('L')
        else:
            grayscale_image = image.convert('L')
        grayscale_image.save(save_path)
    except (ValueError, base64.binascii.Error, IOError, IndexError) as e:
        raise ImageProcessingError(f"Failed to process and save image: {e}")

def parse_prediction_output(output: str) -> list[dict]:
    """
    Parses the standard output from the prediction script to extract class and score information.

    Args:
        output (str): The stdout string from the prediction script.

    Returns:
        list[dict]: A list of dictionaries, where each dictionary contains a 'class_id' and a 'score'.
    """
    predictions = []
    pattern = re.compile(r"\d+\.\s+Class:\s+([\w\d_-]+)\s+\|\s+Fused Score:\s+([\d.]+)")
    for line in output.splitlines():
        match = pattern.search(line)
        if match:
            class_id = match.group(1)
            score = float(match.group(2))
            predictions.append({'class_id': class_id, 'score': round(score, 4)})
    return predictions

def perform_prediction(image_data_url: str, config: dict, samples_cache: list):
    """
    A generator function that performs a full prediction pipeline and yields Server-Sent Events (SSE).

    This function processes an input image, runs an external ML inference script as a subprocess,
    and streams status updates, results, or errors back to the client.

    Args:
        image_data_url (str): The base64 encoded image data URL.
        config (dict): The application configuration dictionary.
        samples_cache (list): A list of dictionary samples used to augment prediction results with image paths.

    Yields:
        str: A formatted string for a Server-Sent Event, containing status updates, final results, or error messages.
    """
    try:
        yield f"data: {json.dumps({'type': 'status', 'message': 'Processing uploaded image...'})}\n\n"
        query_dir = Path(config['QUERY_DIR'])

        if query_dir.exists():
            shutil.rmtree(query_dir)
        
        query_dir.mkdir(exist_ok=True)

        image_path = query_dir / "query_char.png"
        normal_image_path = query_dir / "normal_query_char.png"
        graph_path = query_dir / "query_char.pt"
        process_and_save_image(image_data_url, image_path)
        
        yield f"data: {json.dumps({'type': 'status', 'message': 'Generating graph from image...'})}\n\n"
        convert_image_to_graph(image_path, normal_image_path, graph_path)
    except (ImageProcessingError, Exception) as e:
        error_payload = json.dumps({'type': 'error', 'message': f'Failed during pre-processing: {e}'})
        yield f"data: {error_payload}\n\n"
        return

    command = [
        str(config['PYTHON_EXECUTABLE']), '-m', str(config['PREDICTION_MODULE_PATH']),
        '--fusion_model_path', str(config['FUSION_MODEL_PATH']),
        '--json_path_visual', str(config['JSON_PATH_VISUAL']),
        '--query_img_path', str(image_path),
        '--query_graph_path', str(graph_path),
        '--top_k', str(config['TOP_K'])
    ]

    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding='utf-8',
        bufsize=1
    )

    stderr_output = []
    if process.stderr:
        for line in iter(process.stderr.readline, ''):
            line = line.strip()
            stderr_output.append(line)
            if line.startswith("STATUS:"):
                message = line.replace("STATUS:", "").strip()
                yield f"data: {json.dumps({'type': 'status', 'message': message})}\n\n"

    stdout, _ = process.communicate()
    
    if process.returncode != 0:
        full_error_message = '\n'.join(stderr_output)
        error_payload = json.dumps({'type': 'error', 'message': f'Prediction script failed:\n\n{full_error_message}'})
        yield f"data: {error_payload}\n\n"
        return

    predictions = parse_prediction_output(stdout)
    if not predictions:
        error_payload = json.dumps({'type': 'error', 'message': f'Could not parse final predictions from script output: {stdout}'})
        yield f"data: {error_payload}\n\n"
        return

    id_to_path_map = {f"{sample['dataset']}_{sample['id']}": sample['path'] for sample in samples_cache}
    for p in predictions:
        p['image_path'] = id_to_path_map.get(p['class_id'], None)

    result_payload = json.dumps({'type': 'result', 'predictions': predictions})
    yield f"data: {result_payload}\n\n"

def process_query_and_update_embeddings(config: dict):
    """
    Executes an embedding script for the last drawn query and updates the embedding visualization data.

    This function locates the query image and graph files, runs a script to generate their
    embeddings, and updates a JSON file used for 3D visualization.

    Args:
        config (dict): The application configuration dictionary.

    Returns:
        tuple[bool, str]: A tuple containing a boolean indicating success and a message.
    """
    image_path = config['QUERY_DIR'] / "query_char.png"
    graph_path = config['QUERY_DIR'] / "query_char.pt"

    if not image_path.exists() or not graph_path.exists():
        error_msg = f"Error: Query files not found."
        print(error_msg)
        return False, error_msg

    command = [
        str(config['PYTHON_EXECUTABLE']), '-m', str(config['ADD_QUERY_EMBED_MODULE_PATH']),
        '--model_path', str(config['FUSION_MODEL_PATH']),
        '--pca_path', str(config['PCA_MODEL_PATH']),
        '--image_path', str(image_path),
        '--graph_path', str(graph_path),
        '--embeddings_json_path', str(config['EMBEDDING_PATH']),
        '--num_classes', str(config['NUMBER_OF_CLASS'])
    ]
    try:
        print(f"Executing command: {' '.join(command)}")
        result = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True
        )
        success_msg = f"Successfully processed query.\nOutput:\n{result.stdout}"
        print(success_msg)
        return True, success_msg

    except subprocess.CalledProcessError as e:
        error_msg = f"Failed to process query.\nError:\n{e.stderr}"
        print(error_msg)
        return False, error_msg
# code/demo/app/routes.py
from flask import current_app, jsonify, render_template, request, Response
from code.demo.app import services
from pathlib import Path
import json

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / 'data'

def load_dictionary_samples():
    """
    Loads dictionary samples from a JSON file into memory at application startup.

    Returns:
        list: A list of sample dictionaries, or an empty list if loading fails.
    """
    json_path = PROJECT_ROOT / 'app' / 'dictionary_samples.json'
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            print("Loading dictionary samples into memory cache...")
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError) as e:
        print(f"CRITICAL ERROR: Could not load dictionary data from {json_path}. Error: {e}")
        return []

SAMPLES_CACHE = load_dictionary_samples()

@current_app.route('/')
def index():
    """
    Renders the main landing page of the application.

    Returns:
        A rendered HTML template for the home page.
    """
    return render_template('index.html')

@current_app.route('/model')
def model():
    """
    Renders the model demonstration page with the drawing canvas.

    Returns:
        A rendered HTML template for the model demo page.
    """
    return render_template('model.html')

@current_app.route('/dictionary')
def dictionary():
    """
    Renders the data dictionary page, providing all cached samples to the template.

    Returns:
        A rendered HTML template for the dictionary explorer page.
    """
    return render_template('dictionary.html', samples=SAMPLES_CACHE)

@current_app.route('/space')
def embedding_space_page():
    """
    Serves the 3D embedding space visualization page.

    This route first attempts to process the last query to generate its embedding.
    If successful, it renders the visualization page. If not, it redirects back to the model page.

    Returns:
        A rendered HTML template for the embedding space or model page.
    """
    success, message = services.process_query_and_update_embeddings(current_app.config)
    
    if success:
        return render_template('space.html')
    else:
        current_app.logger.warning(f"Could not generate visualization. Error: {message}", "danger")
        return render_template('model.html') 

@current_app.route('/predict', methods=['POST'])
def predict():
    """
    Handles the prediction API request from the frontend.

    It receives image data, passes it to the prediction service, and streams the
    response back to the client using a Server-Sent Events (SSE) stream.

    Returns:
        Response: A Flask Response object with a 'text/event-stream' mimetype for SSE.
    """
    if 'imageData' not in request.json:
        current_app.logger.warning("Prediction request received without image data.")
        return jsonify({'error': 'No image data received'}), 400

    image_data_url = request.json['imageData']
    
    try:
        return Response(
            services.perform_prediction(image_data_url, current_app.config, SAMPLES_CACHE),
            mimetype='text/event-stream'
        )
    
    except services.ImageProcessingError as e:
        current_app.logger.error(f"Image processing failed: {e}")
        return jsonify({'error': 'Image data is invalid or corrupted.', 'details': str(e)}), 400
        
    except Exception as e:
        current_app.logger.critical(f"An unexpected error occurred: {e}", exc_info=True)
        return jsonify({'error': 'An unexpected server error occurred.'}), 500
# tests/test_routes.py
import json
from unittest.mock import patch

def test_home_page(client):
    """Test that the home page loads correctly."""
    response = client.get('/')
    assert response.status_code == 200

def test_model_page(client):
    """Test that the model demo page loads correctly."""
    response = client.get('/model')
    assert response.status_code == 200

def test_predict_missing_data(client):
    """Test the /predict endpoint with no imageData."""
    response = client.post('/predict', json={})
    assert response.status_code == 400
    json_data = response.get_json()
    assert 'error' in json_data
    assert json_data['error'] == 'No image data received'

@patch('code.demo.app.routes.services.perform_prediction')
def test_predict_success(mock_perform_prediction, client):
    """
    Test a successful prediction by mocking the entire service layer.
    This isolates the test to only the route's logic.
    """
    mock_sse_events = [
        f"data: {json.dumps({'type': 'status', 'message': 'Processing...'})}\n\n",
        f"data: {json.dumps({'type': 'result', 'predictions': [{'class_id': 'test-id', 'score': 0.99, 'image_path': 'img/test.jpg'}]})}\n\n"
    ]
    mock_perform_prediction.return_value = iter(mock_sse_events)

    response = client.post('/predict', json={'imageData': 'data:image/png;base64,fakeimagedata'})

    assert response.status_code == 200
    assert response.mimetype == 'text/event-stream'
    
    response_data = response.get_data(as_text=True)
    assert mock_sse_events[0] in response_data
    assert mock_sse_events[1] in response_data
    
    mock_perform_prediction.assert_called_once()
    args, kwargs = mock_perform_prediction.call_args
    assert args[0] == 'data:image/png;base64,fakeimagedata'
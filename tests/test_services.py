# tests/test_services.py
import json
from unittest.mock import patch, MagicMock

from code.demo.app.services import parse_prediction_output, perform_prediction

def test_parse_prediction_output_success():
    """
    Tests that the parser correctly extracts class IDs and scores
    from the expected script output format.
    """
    mock_stdout = """
    Some loading text...
    Model loaded successfully.
    Starting prediction...
    1. Class: class_123   | Fused Score: 0.98765
    2. Class: another-id-456 | Fused Score: 0.5432
    3. Class: third_place    | Fused Score: 0.1111
    Some trailing text...
    """
    expected = [
        {'class_id': 'class_123', 'score': 0.9877},
        {'class_id': 'another-id-456', 'score': 0.5432},
        {'class_id': 'third_place', 'score': 0.1111},
    ]
    
    result = parse_prediction_output(mock_stdout)
    assert result == expected

def test_parse_prediction_output_no_matches():
    """
    Tests that the parser returns an empty list when the output
    format is unexpected and contains no matches.
    """
    mock_stdout = "An error occurred. No predictions could be made."
    result = parse_prediction_output(mock_stdout)
    assert result == []

class MockConfig:
    """A dummy config class for testing the service function in isolation."""
    def __getitem__(self, key):
        return {
            'QUERY_DIR': '/tmp/test_queries',
            'PYTHON_EXECUTABLE': 'python',
            'PREDICTION_MODULE_PATH': 'dummy.module',
            'FUSION_MODEL_PATH': 'dummy.pth',
            'JSON_PATH_VISUAL': 'dummy.json',
            'TOP_K': 5
        }.get(key)

DUMMY_SAMPLES_CACHE = [
    {'dataset': 'test_db', 'id': 'class_123', 'path': 'img/class_123.jpg'},
    {'dataset': 'test_db', 'id': 'another-id-456', 'path': 'img/another-id-456.png'}
]

@patch('code.demo.app.services.shutil.rmtree')
@patch('code.demo.app.services.Path.mkdir')
@patch('code.demo.app.services.process_and_save_image')
@patch('code.demo.app.services.convert_image_to_graph')
@patch('subprocess.Popen')
def test_perform_prediction_success(mock_popen, mock_convert, mock_process_img, mock_mkdir, mock_rmtree):
    """
    Tests the perform_prediction generator on a successful run.
    It mocks the subprocess call to simulate a successful ML script execution.
    """
    mock_process = MagicMock()
    mock_process.returncode = 0
    
    mock_process.stderr.readline.side_effect = [
        "STATUS: Loading model...",
        "STATUS: Performing inference...",
        ""
    ]

    mock_process.communicate.return_value = (
        "1. Class: test_db_class_123 | Fused Score: 0.95\n2. Class: test_db_another-id-456 | Fused Score: 0.80",
        ""
    )
    mock_popen.return_value = mock_process

    generator = perform_prediction("fake_image_data", MockConfig(), DUMMY_SAMPLES_CACHE)
    results = [json.loads(event.replace("data: ", "")) for event in generator]

    assert any(res['type'] == 'status' and res['message'] == 'Loading model...' for res in results)
    assert any(res['type'] == 'status' and res['message'] == 'Performing inference...' for res in results)
    
    final_result = next(res for res in results if res['type'] == 'result')
    predictions = final_result['predictions']
    
    assert len(predictions) == 2
    assert predictions[0]['class_id'] == 'test_db_class_123'
    assert predictions[0]['score'] == 0.95
    assert predictions[0]['image_path'] == 'img/class_123.jpg'
    assert predictions[1]['class_id'] == 'test_db_another-id-456'
    assert predictions[1]['image_path'] == 'img/another-id-456.png'
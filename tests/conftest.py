# tests/conftest.py
from code.demo.app import create_app
from code.demo.config import Config

import pytest

@pytest.fixture(scope='module')
def app():
    """
    Pytest fixture to create and configure a new app instance for each test module.
    
    Using 'module' scope is efficient as the app is set up only once per test file.
    It yields the app within an application context.
    """
    app = create_app(Config)
    
    with app.app_context():
        yield app

@pytest.fixture
def client(app):
    """
    Pytest fixture to provide a test client for the application.
    
    The client allows making simulated requests to the app's endpoints without
    running a live server.

    Args:
        app: The 'app' fixture, which provides the Flask application instance.
    
    Returns:
        A Flask test client instance.
    """
    return app.test_client()
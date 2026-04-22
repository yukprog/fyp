# code/demo/app/__init__.py
import logging
from flask import Flask
from code.demo.config import Config

def create_app(config_class=Config):
    """Factory function to create the Flask app."""
    app = Flask(__name__, instance_relative_config=True)
    app.config.from_object(config_class)
    
    try:
        app.config['QUERY_DIR'].mkdir(parents=True, exist_ok=True)
    except OSError:
        pass

    logging.basicConfig(level=logging.INFO,
                        format='%(asctime)s %(levelname)s: %(message)s [in %(pathname)s:%(lineno)d]')

    with app.app_context():
        from . import routes

    app.logger.info("Character Recognition App startup complete.")
    
    return app
# run_app.py
from code.demo.app import create_app
from code.demo.config import Config

app = create_app(Config)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
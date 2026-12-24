import os

from flask import Flask,request
from config import Config
from routes import register_routes
from services.active_dataset import get_active_dataset,get_active_profile
from services.column_detection import get_unique_machines

def create_app(test_config=None):
    app = Flask(__name__)
    app.config.from_object(Config)
    if test_config: app.config.update(test_config)
    register_routes(app)
    @app.context_processor
    def machine_context():
        df,active=get_active_dataset()
        profile=get_active_profile(df,active)
        return {
            'active_dataset':active,
            'machine_profile':profile,
            'machine_options':get_unique_machines(df,profile),
            'selected_machine':request.args.get('machine','')
        }
    return app

app = create_app()
if __name__ == '__main__':
    app.run(
        host='0.0.0.0',
        port=int(os.environ.get('PORT', '5000')),
        debug=os.environ.get('FLASK_DEBUG', '').lower() == 'true',
    )

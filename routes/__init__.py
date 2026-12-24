from .dashboard import bp as dashboard_bp
from .equipment import bp as equipment_bp
from .prediction import bp as prediction_bp
from .maintenance import bp as maintenance_bp
from .anomalies import bp as anomalies_bp
from .analytics import bp as analytics_bp
from .reports import bp as reports_bp
from .alerts import bp as alerts_bp
from .dataset_explorer import bp as dataset_explorer_bp
from .model_performance import bp as model_performance_bp

def register_routes(app):
    for bp in (dashboard_bp,equipment_bp,prediction_bp,maintenance_bp,alerts_bp,
               anomalies_bp,dataset_explorer_bp,model_performance_bp,analytics_bp,reports_bp):
        app.register_blueprint(bp)

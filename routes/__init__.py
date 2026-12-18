from .dashboard import bp as dashboard_bp
from .equipment import bp as equipment_bp
from .prediction import bp as prediction_bp
from .maintenance import bp as maintenance_bp
from .anomalies import bp as anomalies_bp
from .analytics import bp as analytics_bp
from .reports import bp as reports_bp

def register_routes(app):
    for bp in (dashboard_bp, equipment_bp, prediction_bp, maintenance_bp, anomalies_bp, analytics_bp, reports_bp):
        app.register_blueprint(bp)

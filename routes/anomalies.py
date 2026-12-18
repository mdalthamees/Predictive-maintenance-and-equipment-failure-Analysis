from flask import Blueprint,render_template,current_app
from services.data_loader import read_sample
from ml.anomaly_detection import detect_anomalies
bp=Blueprint('anomalies',__name__)
@bp.get('/anomalies')
def anomalies():
 df=read_sample(current_app.config['SAMPLE_DATA']); rows=detect_anomalies(df)
 return render_template('anomalies.html',page='Anomaly Detection',rows=rows)

import pandas as pd
from ml.anomaly_detection import detect_anomalies

def test_anomaly_detector_runs():
 df=pd.DataFrame({'machine_id':['a']*20,'air_temperature':list(range(19))+[500],'vibration':list(range(20))})
 assert isinstance(detect_anomalies(df),list)

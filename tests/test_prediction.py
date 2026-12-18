import pandas as pd
from ml.failure_prediction import train_compare

def test_prediction_metrics():
 df=pd.DataFrame({'machine_id':[f'm{i}' for i in range(80)],'temperature':[i%10 for i in range(80)],'machine_failure':[i%2 for i in range(80)]})
 r=train_compare(df); assert r['comparison'] and 'confusion_matrix' in r and r['best']['f1']>=0

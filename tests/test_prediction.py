import pandas as pd
from ml.failure_prediction import train_compare
from ml.prediction_engine import train_supervised,train_unsupervised

def test_prediction_metrics():
 df=pd.DataFrame({'machine_id':[f'm{i}' for i in range(80)],'temperature':[i%10 for i in range(80)],'machine_failure':[i%2 for i in range(80)]})
 r=train_compare(df); assert r['comparison'] and 'confusion_matrix' in r and r['best']['f1']>=0
 assert any(model['model']=='XGBoost' for model in r['comparison'])

def test_dynamic_supervised_engine_categorical_and_machine_predictions():
 df=pd.DataFrame({
  'asset_code':[f'A{i%4}' for i in range(60)],
  'asset_type':['Motor','Pump','Motor','Pump']*(15),
  'recorded_at':pd.date_range('2026-01-01',periods=60,freq='h').astype(str),
  'temperature':[20+i%8 for i in range(60)],
  'pressure':[5+i%5 for i in range(60)],
  'failure_flag':[1 if i%10==0 or i>=48 else 0 for i in range(60)]
 })
 result=train_supervised(df,'failure_flag')
 assert result['status']=='trained'
 assert result['mode']=='supervised'
 assert result['machine_predictions']
 assert result['explanations']
 assert result['split_method']=='Chronological 75/25 split'

def test_dynamic_unsupervised_engine_without_target():
 df=pd.DataFrame({
  'equipment_id':[f'Unit-{i%5}' for i in range(40)],
  'temperature':[20+i%10 for i in range(40)],
  'pressure':[30+(i*3)%20 for i in range(40)],
  'vibration':[1+(i*7)%12 for i in range(40)]
 })
 result=train_unsupervised(df)
 assert result['status']=='trained'
 assert result['mode']=='unsupervised'
 assert result['target'] is None
 assert result['anomaly_rows']
 assert 'verified failure probabilities' in result['note']

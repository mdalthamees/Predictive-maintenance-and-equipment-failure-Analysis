import pandas as pd
from ml.failure_prediction import train_compare
from ml.prediction_engine import normalize_binary_target,select_features,train_supervised,train_unsupervised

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

def test_binary_target_normalization_supports_failure_and_arbitrary_labels():
 failure,classes=normalize_binary_target(pd.Series(['OK','FAIL']*20))
 assert classes==[0,1]
 assert failure.iloc[0]==0
 assert failure.iloc[1]==1

 arbitrary,classes=normalize_binary_target(pd.Series(['running','stopped']*20))
 assert classes==[0,1]
 assert set(arbitrary.unique())=={0,1}

def test_supervised_engine_trains_on_selected_uploaded_target_without_outcome_leakage():
 df=pd.DataFrame({
  'equipment_id':[f'M{i%4}' for i in range(80)],
  'recorded_at':pd.date_range('2026-01-01',periods=80,freq='h').astype(str),
  'vibration':[float(i%13) for i in range(80)],
  'failure_flag':['FAIL' if i%2 else 'OK' for i in range(80)],
  'Status':['FAIL' if i%2 else 'OK' for i in range(80)]
 })
 result=train_supervised(df,'Status')
 assert result['target']=='Status'
 assert 'vibration' in result['feature_columns']
 assert 'failure_flag' not in result['feature_columns']
 assert 'Status' not in result['feature_columns']

def test_feature_selection_excludes_other_outcome_and_status_columns():
 df=pd.DataFrame({
  'vibration':[1,2,3,4],
  'machine_failure':[0,1,0,1],
  'maintenance_state':['normal','fault','normal','fault'],
  'failure_within_24h':[0,1,0,1]
 })
 features=select_features(df,'machine_failure')
 assert features.columns.tolist()==['vibration']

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

import pytest
from io import BytesIO
pytest.importorskip('flask')
from app import create_app

def test_all_pages():
 app=create_app({'TESTING':True}); c=app.test_client()
 for path in ['/','/equipment','/prediction','/dataset-explorer','/model-performance','/maintenance','/alerts','/anomalies','/analytics','/reports']:
  r=c.get(path); assert r.status_code==200, path

def test_prediction_page_shows_failure_risk_bar_chart(monkeypatch):
 from routes import prediction as prediction_route
 monkeypatch.setattr(prediction_route,'train_compare',lambda *args,**kwargs:{
  'status':'trained',
  'mode':'supervised',
  'machine_predictions':[
   {'machine_id':'M1','prediction':0,'failure_risk':0.2,'risk_category':'Low risk'},
   {'machine_id':'M2','prediction':1,'failure_risk':0.8,'risk_category':'High risk'},
  ],
 })
 response=create_app({'TESTING':True}).test_client().post('/prediction')
 assert response.status_code==200
 assert b'Failure Risk by Machine' in response.data
 assert b'Plotly.newPlot' in response.data
 assert b'Latest Machine-wise Predictions' in response.data

def test_dynamic_dataset_upload_replaces_active_dataset():
 app=create_app({'TESTING':True})
 app.config['UPLOAD_FOLDER']='data/uploads'
 app.config['PROCESSED_FOLDER']='data/processed'
 c=app.test_client()
 first=(b'machine_id,value,event_date\nA,10,2026-01-01\nA,10,2026-01-01\nB,,2026-01-02\n',
         'first.csv')
 response=c.post('/analytics',data={
  'dataset':(BytesIO(first[0]),first[1]),
  'cleaning_options_submitted':'1',
  'remove_duplicates':'on',
  'fill_numeric':'on',
  'fill_categorical':'on',
  'parse_dates':'on'
 },content_type='multipart/form-data')
 assert response.status_code==200
 assert b'Total Rows' in response.data
 assert b'B' in response.data
 csv_response=c.get('/analytics/download/csv')
 assert csv_response.status_code==200
 assert b'machine_id' in csv_response.data

 second=(b'asset,measurement,status\nX,100,normal\nY,200,failed\n',
         'second.csv')
 response=c.post('/analytics',data={
  'dataset':(BytesIO(second[0]),second[1]),
  'cleaning_options_submitted':'1'
 },content_type='multipart/form-data')
 assert response.status_code==200
 assert b'second.csv' in response.data
 assert b'>machine_id<' not in response.data
 assert b'X' in response.data

def test_manual_column_mapping_and_machine_filter():
 app=create_app({'TESTING':True})
 c=app.test_client()
 csv_data=(b'UnitRef,MachineDescription,EventTime,PressureValue,Status\n'
            b'U1,Hydraulic Press,2026-03-01,10,OK\n'
            b'U2,Conveyor Line,2026-03-02,12,FAIL\n')
 response=c.post('/analytics',data={
  'dataset':(BytesIO(csv_data),'plant.csv'),
  'cleaning_options_submitted':'1'
 },content_type='multipart/form-data')
 assert response.status_code==200
 assert b'Hydraulic Press' in response.data

 response=c.post('/analytics',data={
  'action':'save_mapping',
  'machine_id':'UnitRef',
  'machine_name':'MachineDescription',
  'timestamp':'EventTime',
  'failure_target':'Status',
  'sensor_columns':'PressureValue'
 })
 assert response.status_code==302

 response=c.get('/analytics?machine=U2')
 assert response.status_code==200
 assert b'Conveyor Line' in response.data
 assert b'<td>Hydraulic Press</td>' not in response.data

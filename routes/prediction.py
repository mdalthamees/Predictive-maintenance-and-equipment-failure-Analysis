from flask import Blueprint,render_template,request,current_app,flash,redirect,url_for
from services.data_loader import read_sample,load_frame
from ml.failure_prediction import train_compare
from services.active_dataset import get_active_dataset
from flask import session
from services.column_detection import filter_by_machine
from pathlib import Path
from ml.prediction_engine import load_engine
bp=Blueprint('prediction',__name__)
@bp.route('/prediction',methods=['GET','POST'])
def prediction():
 df,active=get_active_dataset(); result=None; error=None
 profile=active.get('profile')
 if profile is None:
  from services.column_detection import detect_column_profile
  profile=detect_column_profile(df)
 if profile:
  df=filter_by_machine(df,profile,request.args.get('machine'))
 if request.method=='POST':
  try:
   storage_path=None
   if active['id']:
    storage_path=Path(current_app.config['PROCESSED_FOLDER'])/active['id']/'prediction_engine.joblib'
   target=request.form.get('target') or None
   if target=='':
    target=None
   result=train_compare(df,target,profile,storage_path)
   session['prediction_dataset_id']=active['id']
  except Exception as e: error=str(e)
 if request.method=='GET' and result is None and active['id']:
  storage_path=Path(current_app.config['PROCESSED_FOLDER'])/active['id']/'prediction_engine.joblib'
  if storage_path.exists():
   try:
    artifact=load_engine(storage_path)
    result={
     'status':'trained',
     'mode':artifact['mode'],
     'target':artifact.get('target'),
     'comparison':artifact.get('comparison',[]),
     'best':artifact.get('best'),
     'confusion_matrix':artifact.get('confusion_matrix'),
     'split_method':artifact.get('split_method','Previously stored engine'),
     'training_rows':artifact.get('training_rows'),
     'evaluation_rows':artifact.get('evaluation_rows'),
     'machine_predictions':artifact.get('machine_predictions',[]),
     'anomaly_rows':artifact.get('anomaly_rows',[]),
     'explanations':[{'feature':column,'importance':None,'explanation':'Stored model feature.'} for column in artifact.get('feature_columns',[])],
     'note':'The trained engine artifact is stored for this active dataset.'
    }
   except Exception:
    result=None
 active_profile_columns=list(df.columns)
 return render_template('prediction.html',page='Failure Prediction',result=result,error=error,profile=profile,active_profile_columns=active_profile_columns)

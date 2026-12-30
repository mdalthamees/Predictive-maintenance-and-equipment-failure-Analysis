from flask import Blueprint,render_template,request,current_app,session
from services.active_dataset import get_active_dataset
from services.column_detection import filter_by_machine,detect_column_profile
from pathlib import Path
from ml.prediction_engine import load_engine,train_dynamic,dashboard_targets
from ml.prediction_engine import save_engine
import pandas as pd
import plotly.express as px
bp=Blueprint('prediction',__name__)
@bp.route('/prediction',methods=['GET','POST'])
def prediction():
 df,active=get_active_dataset(); result=None; error=None
 profile=active.get('profile')
 if profile is None: profile=detect_column_profile(df)
 machine=request.values.get('machine','')
 df=filter_by_machine(df,profile,machine)
 binary_targets,regression_targets=dashboard_targets(df,profile)
 allowed_targets=set(binary_targets+regression_targets)
 selected_target=request.values.get('target',session.get('prediction_target',''))
 if selected_target and selected_target not in allowed_targets:
  selected_target=''
 if request.method=='POST':
  try:
   storage_path=None
   if active['id']:
    storage_path=Path(current_app.config['PROCESSED_FOLDER'])/active['id']/'prediction_engine.joblib'
   selected_target=request.form.get('target','').strip()
   result=train_dynamic(df,selected_target,profile,storage_path,machine)
   selected_target=result.get('target') or ''
   session['prediction_target']=selected_target
   session['prediction_mode']=result.get('mode','unsupervised')
   session['prediction_result']={
    'status':'trained','target':selected_target,'mode':session['prediction_mode'],
    'best':result.get('best'),'comparison':result.get('comparison',[]),
    'training_rows':result.get('training_rows'),'evaluation_rows':result.get('evaluation_rows'),
    'machine_predictions':result.get('machine_predictions',[]),
    'machine_filter':machine
   }
   if storage_path and result.get('artifact'):
    result['artifact']['machine_filter']=machine or ''
    save_engine(storage_path,result['artifact'])
   session['prediction_dataset_id']=active['id']
  except Exception as e:
   error=f'Training could not complete for this machine slice: {e}'
   result=None
 if request.method=='GET' and result is None and active['id']:
  storage_path=Path(current_app.config['PROCESSED_FOLDER'])/active['id']/'prediction_engine.joblib'
  if storage_path.exists():
   try:
    artifact=load_engine(storage_path)
    if artifact.get('machine_filter','')!=(machine or ''):
     raise ValueError('Stored model belongs to a different machine filter.')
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
     'predictions':artifact.get('predictions'),
     'actual':artifact.get('actual'),
     'probabilities':artifact.get('probabilities'),
     'y_test':artifact.get('y_test'),
     'explanations':[{'feature':column,'importance':None,'explanation':'Stored model feature.'} for column in artifact.get('feature_columns',[])],
     'note':'The trained engine artifact is stored for this active dataset.'
    }
   except Exception:
    result=None
 if result is None and request.method=='GET':
  saved=session.get('prediction_result',{})
  if saved.get('machine_filter','')==(machine or '') and session.get('prediction_dataset_id')==active.get('id'):
   result=saved
 charts={}
 regression_rows=[]
 if result and result.get('mode')=='regression':
  actual=result.get('actual',[])
  predicted=result.get('predictions',[])
  regression_rows=[{'actual':a,'predicted':p} for a,p in zip(actual,predicted)][:20]
  if actual and predicted:
   fig=px.scatter(
    x=actual,y=predicted,labels={'x':f'Actual {result.get("target","")}',
                                 'y':f'Predicted {result.get("target","")}'},
    title=f'{result.get("target", "Sensor")} forecast: actual vs predicted'
   )
   fig.update_layout(template='plotly_white',height=360,paper_bgcolor='rgba(255,255,255,0)',
                     font={'family':'DM Sans, Arial','color':'#263746'})
   charts['regression_fit']=fig.to_html(full_html=False,include_plotlyjs='cdn',config={'displaylogo':False,'responsive':True})
 score_title='Anomaly Score Distribution'
 score_axis='Anomaly score'
 score_explanation='Each bar counts records in an anomaly-score range. Scores farther below zero indicate more unusual sensor patterns.'
 anomaly_rows=result.get('anomaly_rows',[]) if result else []
 if not anomaly_rows:
  try:
   from ml.prediction_engine import train_unsupervised
   anomaly_rows=train_unsupervised(df,profile).get('anomaly_rows',[])
  except Exception:
   anomaly_rows=[]
 score_frame=pd.DataFrame(anomaly_rows)
 score_column='anomaly_score'
 if not score_frame.empty and score_column in score_frame:
  score_values=pd.to_numeric(score_frame[score_column],errors='coerce').dropna()
  if not score_values.empty:
   fig=px.histogram(
    x=score_values,
    nbins=20,
    labels={'x':score_axis,'count':'Records'},
    color_discrete_sequence=['#2878B5'],
   )
   fig.update_layout(
    template='plotly_white',
    title=score_title,
    height=390,
    paper_bgcolor='rgba(255,255,255,0)',
    font={'family':'DM Sans, Arial','color':'#263746'},
    margin={'l':60,'r':20,'t':55,'b':55},
    hovermode='closest',
   )
   fig.update_xaxes(title=score_axis)
   fig.update_yaxes(title='Records')
   charts['score_distribution']=fig.to_html(
    full_html=False,
    include_plotlyjs='cdn',
    config={'displaylogo':False,'responsive':True,'scrollZoom':True},
   )
 return render_template('prediction.html',page='Failure Prediction',result=result,error=error,profile=profile,
                        binary_targets=binary_targets,regression_targets=regression_targets,
                        selected_target=selected_target,machine_filter=machine,charts=charts,
                        regression_rows=regression_rows,
                        score_distribution_title=score_title,score_distribution_explanation=score_explanation)

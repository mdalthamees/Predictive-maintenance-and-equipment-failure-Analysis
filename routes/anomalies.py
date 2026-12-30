from flask import Blueprint,render_template,current_app,request
from ml.anomaly_detection import detect_anomalies
from services.active_dataset import get_active_dataset
from services.column_detection import filter_by_machine
from services.weakness_detection import detect_machine_weaknesses
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
from sklearn.ensemble import IsolationForest


def _chart(fig,title):
 fig.update_layout(template='plotly_white',title=title,height=340,paper_bgcolor='rgba(255,255,255,0)',
                   font={'family':'DM Sans, Arial','color':'#263746'},
                   margin={'l':55,'r':20,'t':55,'b':45})
 return fig.to_html(full_html=False,include_plotlyjs='cdn',
                    config={'displaylogo':False,'responsive':True,'scrollZoom':True,
                            'modeBarButtonsToRemove':['lasso2d','select2d']})
bp=Blueprint('anomalies',__name__)
@bp.get('/anomalies')
def anomalies():
 df,active=get_active_dataset(); profile=active.get('profile')
 if profile is None:
  from services.column_detection import detect_column_profile
  profile=detect_column_profile(df)
 if profile:
  df=filter_by_machine(df,profile,request.args.get('machine'))
 rows=detect_anomalies(df,profile)
 weaknesses=detect_machine_weaknesses(df,profile)
 charts={}
 if weaknesses:
  frame=pd.DataFrame(weaknesses)
  fig=px.bar(frame,x='actual_value',y='sensor_label',color='severity',
             orientation='h',color_discrete_map={'High':'#C94A4A','Medium':'#D89A24','Low':'#2878B5'},
             hover_data=['machine_name','reference','reason','action'],
             labels={'actual_value':'Actual reading','sensor_label':'Sensor parameter','severity':'Severity'})
  charts['weakness_readings']=_chart(fig,'Weakness Actual Readings')
  fig=px.scatter(frame,x='machine_name',y='sensor_label',size='actual_value',color='severity',
                 color_discrete_map={'High':'#C94A4A','Medium':'#D89A24','Low':'#2878B5'},
                 hover_data=['actual','reference','reason','action'],
                 labels={'machine_name':'Machine','sensor_label':'Sensor parameter'})
  charts['weakness_matrix']=_chart(fig,'Weakness Matrix')
 sensors=[c for c in (profile or {}).get('sensor_columns',[]) if c in df.columns]
 if sensors and len(df)>=10:
  values=df[sensors].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan)
  values=values.fillna(values.median()).fillna(0)
  detector=IsolationForest(contamination='auto',random_state=42).fit(values)
  labels=detector.predict(values)
  scores=detector.decision_function(values)
  mild_cut=float(np.quantile(scores[labels==1],.15)) if (labels==1).any() else 0
  categories=np.where(labels==-1,'Critical Anomaly',np.where(scores<=mild_cut,'Mild Anomaly','Normal'))
  counts=pd.Series(categories).value_counts().reindex(['Normal','Mild Anomaly','Critical Anomaly'],fill_value=0)
  pie=pd.DataFrame({'category':counts.index,'records':counts.values})
  pie=pie[pie.records>0]
  fig=px.pie(pie,names='category',values='records',color='category',hole=.32,
             category_orders={'category':['Normal','Mild Anomaly','Critical Anomaly']},
             color_discrete_map={'Normal':'#2E9D78','Mild Anomaly':'#D89A24','Critical Anomaly':'#C94A4A'},
             labels={'category':'Anomaly severity','records':'Records'})
  fig.update_traces(textinfo='label+percent',hovertemplate='%{label}<br>Records: %{value}<br>Share: %{percent}<extra></extra>')
  fig.update_layout(legend_title_text='Severity')
  charts['anomaly_distribution']=_chart(fig,'Anomaly Score / Severity Distribution')
 return render_template('anomalies.html',page='Weakness Detection',rows=rows,
                       weaknesses=weaknesses,charts=charts)

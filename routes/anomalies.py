from flask import Blueprint,render_template,current_app,request
from ml.anomaly_detection import detect_anomalies
from services.active_dataset import get_active_dataset
from services.column_detection import filter_by_machine
from services.weakness_detection import detect_machine_weaknesses
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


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
 if rows:
  anomaly_frame=pd.DataFrame(rows)
  fig=px.histogram(anomaly_frame,x='score',nbins=20,color_discrete_sequence=['#2878B5'],
                   labels={'score':'Anomaly score'})
  charts['anomaly_distribution']=_chart(fig,'Anomaly Score Distribution')
 return render_template('anomalies.html',page='Weakness Detection',rows=rows,
                       weaknesses=weaknesses,charts=charts)

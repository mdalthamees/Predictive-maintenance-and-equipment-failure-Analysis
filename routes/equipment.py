from flask import Blueprint,render_template,current_app,request
from services.data_loader import read_sample
from services.analytics_engine import analytics_summary,health_table
from services.equipment_health import calculate_dynamic_health
from services.active_dataset import get_active_dataset
from services.column_detection import filter_by_machine
from services.weakness_detection import detect_machine_weaknesses
import pandas as pd
import plotly.express as px


def _chart(fig,title):
    fig.update_layout(template='plotly_white',title=title,height=340,paper_bgcolor='rgba(255,255,255,0)',
                      font={'family':'DM Sans, Arial','color':'#263746'},
                      margin={'l':55,'r':20,'t':55,'b':45},hovermode='closest')
    return fig.to_html(full_html=False,include_plotlyjs='cdn',
                       config={'displaylogo':False,'responsive':True,'scrollZoom':True,
                               'modeBarButtonsToRemove':['lasso2d','select2d']})
bp=Blueprint('equipment',__name__)
@bp.get('/equipment')
def equipment():
 df,active=get_active_dataset(); profile=active.get('profile')
 if profile is None:
  from services.column_detection import detect_column_profile
  profile=detect_column_profile(df)
 df=filter_by_machine(df,profile,request.args.get('machine'))
 rows,note=calculate_dynamic_health(df,profile)
 weaknesses=detect_machine_weaknesses(df,profile)
 charts={}
 if rows:
  health_frame=pd.DataFrame(rows)
  fig=px.bar(health_frame,x='machine_name',y='health_score',color='status',
             color_discrete_map={'Green':'#2E9D78','Yellow':'#D89A24','Red':'#C94A4A'},
             range_y=[0,100],text='health_score',
             labels={'machine_name':'Machine','health_score':'Health score','status':'Condition'})
  charts['machine_comparison']=_chart(fig,'Machine Health Comparison')

  timestamp=profile.get('timestamp')
  machine_id=profile.get('machine_id')
  if timestamp and timestamp in df.columns:
   trend=df.copy()
   trend['_timestamp']=pd.to_datetime(trend[timestamp],errors='coerce')
   trend=trend.dropna(subset=['_timestamp'])
   if machine_id and machine_id in trend.columns:
    for row in rows:
     machine=row['machine_id']
     selected=trend[trend[machine_id].astype(str)==str(machine)]
     if not selected.empty:
      frame=pd.DataFrame({'timestamp':selected['_timestamp'],'health':row['health_score']})
      if 'health_trend' not in charts:
       fig=px.line(frame,x='timestamp',y='health',markers=True,
                   labels={'timestamp':'Timestamp','health':'Health score'})
       charts['health_trend']=_chart(fig,'Health Trend')
 if weaknesses:
  weak_frame=pd.DataFrame(weaknesses)
  fig=px.bar(weak_frame.groupby(['severity'],as_index=False).size(),x='severity',y='size',
             color='severity',color_discrete_map={'High':'#C94A4A','Medium':'#D89A24','Low':'#2878B5'},
             labels={'severity':'Severity','size':'Detected weaknesses'},text='size')
  charts['weakness_severity']=_chart(fig,'Weakness Severity Distribution')
 return render_template('equipment.html',page='Equipment Health',summary=analytics_summary(df,profile),
                      rows=rows,note=note,weaknesses=weaknesses,charts=charts)

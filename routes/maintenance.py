from flask import Blueprint,render_template,request,redirect,url_for,flash,current_app
from pathlib import Path
import pandas as pd
from services.maintenance_engine_v2 import maintenance_recommendations,maintenance_schedule_frame
from services.active_dataset import get_active_dataset
from services.column_detection import filter_by_machine
from services.column_detection import detect_column_profile
from pathlib import Path
import plotly.express as px
import plotly.graph_objects as go


def chart(fig,title):
 fig.update_layout(template='plotly_white',title=title,height=340,paper_bgcolor='rgba(255,255,255,0)',
                   font={'family':'DM Sans, Arial','color':'#263746'},
                   margin={'l':55,'r':20,'t':55,'b':45},hovermode='closest')
 return fig.to_html(full_html=False,include_plotlyjs='cdn',
                    config={'displaylogo':False,'responsive':True,'scrollZoom':True,
                            'modeBarButtonsToRemove':['lasso2d','select2d']})
bp=Blueprint('maintenance',__name__)
@bp.route('/maintenance',methods=['GET','POST'])
def maintenance():
 df,active=get_active_dataset()
 profile=active.get('profile') or detect_column_profile(df)
 if profile:
  df=filter_by_machine(df,profile,request.args.get('machine'))
 dataset_id=active['id'] or 'synthetic-demo'
 path=Path(current_app.config['PROCESSED_FOLDER'])/dataset_id/'maintenance_status.csv'
 if request.method=='POST':
  try:
   planned_date=request.form.get('planned_date','').strip()
   if not planned_date:
    raise ValueError('Choose a planned date before saving the maintenance update.')
   parsed_date=pd.to_datetime(planned_date,format='%Y-%m-%d',errors='coerce')
   if pd.isna(parsed_date):
    raise ValueError('Enter a valid planned date.')
   path.parent.mkdir(parents=True,exist_ok=True)
   pd.DataFrame([{'machine_id':request.form.get('machine_id'),'status':request.form.get('status'),'planned_date':parsed_date.strftime('%Y-%m-%d'),'notes':request.form.get('notes','')}]).to_csv(path,mode='a',header=not path.exists(),index=False)
   flash('Maintenance update saved to local CSV. Serverless deployments may not retain this file.','success')
  except Exception as exc:
   flash(f'Maintenance update could not be saved: {exc}','error')
  return redirect(url_for('maintenance.maintenance'))
 if path.exists(): updates=pd.read_csv(path).to_dict('records')
 else: updates=[]
 engine_path=Path(current_app.config['PROCESSED_FOLDER'])/active['id']/'prediction_engine.joblib' if active['id'] else None
 rows=maintenance_recommendations(df,profile,engine_path,updates)
 schedule=maintenance_schedule_frame(rows)
 charts={}
 if rows:
  frame=pd.DataFrame(rows)
  priority_counts=frame.groupby('priority',as_index=False).size()
  fig=px.bar(priority_counts,x='priority',y='size',color='priority',
             category_orders={'priority':['Critical','High','Medium','Low']},
             color_discrete_map={'Critical':'#C94A4A','High':'#D89A24','Medium':'#2878B5','Low':'#2E9D78'},
             labels={'priority':'Priority','size':'Machine count'},text='size')
  charts['priority_distribution']=chart(fig,'Maintenance Priority Distribution')
 if not schedule.empty:
  fig=px.timeline(schedule,x_start='date',x_end='date',y='machine',color='status',
                  color_discrete_map={'Upcoming':'#2878B5','Overdue':'#C94A4A'},
                  hover_data=['priority','status'])
  charts['schedule_timeline']=chart(fig,'Maintenance Schedule Timeline')
 if updates:
  history=pd.DataFrame(updates)
  if 'planned_date' in history.columns:
   dated=history.copy()
   dated['planned_date']=pd.to_datetime(dated['planned_date'],errors='coerce')
   dated=dated.dropna(subset=['planned_date'])
   if not dated.empty:
    trend=dated.groupby([dated['planned_date'].dt.date,'status'],as_index=False).size()
    trend=trend.rename(columns={'planned_date':'date','size':'updates'})
    fig=px.line(trend,x='date',y='updates',color='status',markers=True,
                labels={'date':'Maintenance date','updates':'Recorded updates','status':'Status'})
    charts['history_trend']=chart(fig,'Maintenance History Trend')
 return render_template('maintenance.html',page='Maintenance Plan',rows=rows,updates=updates,
                        charts=charts)

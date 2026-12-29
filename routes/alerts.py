from flask import Blueprint,render_template,request,current_app
from services.active_dataset import get_active_dataset
from services.column_detection import detect_column_profile,filter_by_machine
from services.smart_alerts import generate_alerts,alert_history_path,update_alert_history
from pathlib import Path
import pandas as pd
import plotly.express as px


bp=Blueprint('alerts',__name__)


def chart(fig,title):
    fig.update_layout(template='plotly_white',title=title,height=340,paper_bgcolor='rgba(255,255,255,0)',
                      font={'family':'DM Sans, Arial','color':'#263746'},
                      margin={'l':55,'r':20,'t':55,'b':45},hovermode='closest')
    return fig.to_html(full_html=False,include_plotlyjs='cdn',
                       config={'displaylogo':False,'responsive':True,'scrollZoom':True,
                               'modeBarButtonsToRemove':['lasso2d','select2d']})


@bp.get('/alerts')
def alerts():
    df,active=get_active_dataset()
    profile=active.get('profile') or detect_column_profile(df)
    df=filter_by_machine(df,profile,request.args.get('machine'))
    engine_path=Path(current_app.config['PROCESSED_FOLDER'])/active['id']/'prediction_engine.joblib' if active['id'] else None
    alerts=generate_alerts(df,profile,engine_path)
    history_path=alert_history_path(current_app.config['PROCESSED_FOLDER'],active['id']) if active['id'] else None
    history=update_alert_history(alerts,history_path)

    severity=request.args.get('severity','')
    sensor=request.args.get('sensor','')
    filtered=[alert for alert in alerts if (not severity or alert['severity']==severity)
              and (not sensor or alert['sensor']==sensor)]
    filtered_history=[alert for alert in history if (not severity or alert['severity']==severity)
                      and (not sensor or alert['sensor']==sensor)]

    charts={}
    if filtered:
        frame=pd.DataFrame(filtered)
        severity_counts=frame.groupby('severity',as_index=False).size()
        fig=px.bar(severity_counts,x='severity',y='size',color='severity',
                   category_orders={'severity':['Red','Yellow','Green']},
                   color_discrete_map={'Red':'#C94A4A','Yellow':'#D89A24','Green':'#2E9D78'},
                   labels={'severity':'Severity','size':'Alert count'},text='size')
        fig.update_yaxes(rangemode='tozero',dtick=1)
        charts['severity_distribution']=chart(fig,'Alert Severity Distribution')
        machine_counts=frame.groupby(['machine_name','severity'],as_index=False).size()
        fig=px.bar(machine_counts,x='machine_name',y='size',color='severity',
                   barmode='stack',
                   category_orders={'severity':['Red','Yellow','Green']},
                   color_discrete_map={'Red':'#C94A4A','Yellow':'#D89A24','Green':'#2E9D78'},
                   labels={'machine_name':'Machine','size':'Alert count','severity':'Severity'})
        fig.update_yaxes(rangemode='tozero',dtick=1)
        charts['machine_comparison']=chart(fig,'Machine-wise Alert Comparison')
    return render_template('alerts.html',page='Smart Alerts',alerts=filtered,history=history,
                           charts=charts,severity=severity,sensor=sensor,filtered_history=filtered_history,
                           severity_options=['Red','Yellow','Green'],
                           sensor_options=sorted({alert['sensor'] for alert in alerts}))

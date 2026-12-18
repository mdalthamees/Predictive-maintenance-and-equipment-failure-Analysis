from flask import Blueprint, render_template, current_app
from services.data_loader import read_sample
from services.analytics_engine import analytics_summary
import pandas as pd
import plotly.express as px
bp=Blueprint('dashboard',__name__)
@bp.get('/')
def overview():
    df=read_sample(current_app.config['SAMPLE_DATA']); s=analytics_summary(df)
    plot=df.copy(); plot['timestamp']=pd.to_datetime(plot['timestamp'],errors='coerce')
    trend=plot.dropna(subset=['timestamp']).groupby(plot['timestamp'].dt.date)['machine_failure'].sum().reset_index(name='failures')
    trend=trend.rename(columns={'timestamp':'date'})
    fig=px.line(trend,x='date',y='failures',markers=True,template='plotly_dark',title='Failure-labelled records by date')
    fig.update_layout(paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',font_color='#AAB8C8',margin=dict(l=10,r=10,t=45,b=10),height=250)
    chart=fig.to_html(full_html=False,include_plotlyjs='cdn',config={'displayModeBar':False,'responsive':True})
    return render_template('dashboard.html',page='Overview',summary=s,df=df.tail(12).to_dict('records'),chart=chart,demo=True)

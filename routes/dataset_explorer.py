from flask import Blueprint,render_template,request,current_app,send_file
from io import BytesIO
from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from services.active_dataset import get_active_dataset
from services.column_detection import detect_column_profile,filter_by_machine,get_unique_machines
from services.data_validator import validate_data


bp=Blueprint('dataset_explorer',__name__)


def chart(fig,title):
    fig.update_layout(template='plotly_white',title=title,height=330,paper_bgcolor='rgba(255,255,255,0)',
                      font={'family':'DM Sans, Arial','color':'#263746'},
                      margin={'l':55,'r':20,'t':55,'b':45},hovermode='closest')
    return fig.to_html(full_html=False,include_plotlyjs='cdn',
                       config={'displaylogo':False,'responsive':True,'scrollZoom':True,
                               'modeBarButtonsToRemove':['lasso2d','select2d']})


@bp.route('/dataset-explorer',methods=['GET','POST'])
def dataset_explorer():
    df,active=get_active_dataset()
    profile=active.get('profile') or detect_column_profile(df)
    selected_machine=request.args.get('machine','')
    selected_sensor=request.args.get('sensor','')
    filtered=filter_by_machine(df,profile,selected_machine)

    validation=validate_data(filtered)
    numerical=validation['numerical_columns']
    categorical=validation['categorical_columns']
    dates=validation['date_columns']
    machines=get_unique_machines(df,profile)
    sensors=profile.get('sensor_columns') or numerical
    if selected_sensor and selected_sensor not in filtered.columns:
        selected_sensor=''

    charts={}
    missing=filtered.isna().sum()
    missing=missing[missing>0].sort_values(ascending=True)
    if len(missing):
        fig=px.bar(x=missing.values,y=[str(column) for column in missing.index],orientation='h',
                   labels={'x':'Missing values','y':'Column'},color_discrete_sequence=['#C94A4A'])
        charts['missing']=chart(fig,'Missing Values by Column')

    duplicate_count=int(filtered.duplicated().sum())
    quality=validation['quality_score']
    fig=go.Figure(go.Indicator(mode='gauge+number',value=quality,number={'suffix':'%'},
                               gauge={'axis':{'range':[0,100]},'bar':{'color':'#2878B5'},
                                      'steps':[{'range':[0,70],'color':'#F7DADA'},
                                               {'range':[70,90],'color':'#F7EBCB'},
                                               {'range':[90,100],'color':'#D8EDE4'}]}))
    charts['quality']=chart(fig,'Dataset Quality Score')

    if numerical:
        column=selected_sensor if selected_sensor in numerical else numerical[0]
        values=pd.to_numeric(filtered[column],errors='coerce').dropna()
        if len(values):
            fig=px.histogram(filtered,x=column,nbins=30,labels={column:column},
                             color_discrete_sequence=['#2878B5'])
            charts['distribution']=chart(fig,f'{column} Distribution')

    if len(numerical)>=2:
        correlation=filtered[numerical].apply(pd.to_numeric,errors='coerce').corr()
        fig=go.Figure(go.Heatmap(z=correlation.values,x=list(correlation.columns),y=list(correlation.index),
                                 zmin=-1,zmax=1,zmid=0,colorscale='RdBu',
                                 text=[[f'{value:.2f}' for value in row] for row in correlation.values],
                                 texttemplate='%{text}',hovertemplate='%{x} vs %{y}: %{z:.2f}<extra></extra>'))
        charts['correlation']=chart(fig,'Numerical Sensor Correlation')

    timestamp=profile.get('timestamp')
    if selected_sensor and selected_sensor in numerical and timestamp and timestamp in filtered.columns:
        trend=filtered[[timestamp,selected_sensor]].copy()
        trend['_time']=pd.to_datetime(trend[timestamp],errors='coerce')
        trend[selected_sensor]=pd.to_numeric(trend[selected_sensor],errors='coerce')
        trend=trend.dropna(subset=['_time',selected_sensor])
        if not trend.empty:
            fig=px.line(trend,x='_time',y=selected_sensor,markers=True,
                        labels={'_time':'Timestamp',selected_sensor:selected_sensor})
            charts['sensor_trend']=chart(fig,f'{selected_sensor} Trend')

    preview=filtered.head(50)

    if request.method=='POST' or request.args.get('export'):
        export_format=request.args.get('export') or request.form.get('format','csv')
        if export_format=='xlsx':
            output=BytesIO()
            filtered.to_excel(output,index=False)
            output.seek(0)
            return send_file(output,mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
                             as_attachment=True,download_name='filtered_dataset.xlsx')
        output=BytesIO(filtered.to_csv(index=False).encode('utf-8'))
        return send_file(output,mimetype='text/csv',as_attachment=True,download_name='filtered_dataset.csv')

    return render_template('dataset_explorer.html',page='Dataset Explorer',
                           active=active,profile=profile,validation=validation,
                           numerical=numerical,categorical=categorical,dates=dates,
                           machines=machines,sensors=sensors,
                           selected_machine=selected_machine,selected_sensor=selected_sensor,
                           duplicate_count=duplicate_count,preview=preview,
                           preview_columns=list(filtered.columns),charts=charts,
                           filtered_rows=len(filtered))

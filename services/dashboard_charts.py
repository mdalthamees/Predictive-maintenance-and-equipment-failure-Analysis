import pandas as pd
import plotly.express as px


LIGHT_TEMPLATE='plotly_white'
COLORS={'healthy':'#2E9D78','warning':'#D89A24','critical':'#C94A4A','primary':'#2878B5','secondary':'#6B7C93','grid':'#DDE5EC'}
PLOT_CONFIG={'displaylogo':False,'responsive':True,'modeBarButtonsToRemove':['lasso2d','select2d'],'scrollZoom':True}


def _unit(column):
    name=str(column).lower()
    if 'temperature' in name or name.endswith('_temp') or name.endswith('_c') or '[c]' in name:
        return '°C'
    if 'vibration' in name or 'acceleration' in name:
        return 'mm/s'
    if 'pressure' in name:
        return 'bar'
    if 'rpm' in name or 'speed' in name:
        return 'rpm'
    if 'torque' in name:
        return 'Nm'
    if 'hour' in name or 'runtime' in name:
        return 'h'
    if 'voltage' in name:
        return 'V'
    if 'current' in name or 'amp' in name:
        return 'A'
    if 'wear' in name:
        return 'min'
    return ''


def _title_label(column):
    return str(column).replace('_',' ').replace('-',' ').strip().title()


def _layout(fig,height=330):
    fig.update_layout(
        template=LIGHT_TEMPLATE,
        height=height,
        paper_bgcolor='rgba(255,255,255,0)',
        plot_bgcolor='#FFFFFF',
        font={'family':'DM Sans, Arial, sans-serif','size':12,'color':'#263746'},
        margin={'l':55,'r':20,'t':55,'b':45},
        hovermode='closest',
        legend={'orientation':'h','y':-0.18,'x':0}
    )
    fig.update_xaxes(showgrid=True,gridcolor=COLORS['grid'],zeroline=False)
    fig.update_yaxes(showgrid=True,gridcolor=COLORS['grid'],zeroline=False)
    return fig


def chart_html(fig,title,height=330):
    fig=_layout(fig,height=height)
    fig.update_layout(title={'text':title,'x':0.02,'xanchor':'left','font':{'size':16,'color':'#263746'}})
    return fig.to_html(full_html=False,include_plotlyjs='cdn',config=PLOT_CONFIG)


def numeric_columns(df, profile):
    columns=[]
    for column in profile.get('sensor_columns',[]) if profile else []:
        if column in df.columns and pd.api.types.is_numeric_dtype(df[column]):
            columns.append(column)
    if not columns:
        columns=[column for column in df.select_dtypes(include='number').columns
                 if not str(column).lower().startswith(('index','row'))]
    return columns


def build_dashboard_charts(df,profile,health_rows=None):
    charts={}
    if df is None or df.empty:
        return charts
    profile=profile or {}
    health_rows=health_rows or []
    if health_rows:
        status_counts=pd.Series([row['status'] for row in health_rows]).value_counts()
        counts=status_counts.reindex(['Green','Yellow','Red'],fill_value=0).rename_axis('Condition').reset_index(name='Machines')
        counts=counts[counts['Machines']>0]
        if not counts.empty:
            fig=px.bar(counts,x='Condition',y='Machines',color='Condition',
                       color_discrete_map={'Green':COLORS['healthy'],'Yellow':COLORS['warning'],'Red':COLORS['critical']},
                       text='Machines',labels={'Machines':'Machine count'})
            fig.update_xaxes(title_text=None)
            charts['health_status']=chart_html(fig,'Machine Health Status',height=210)

    numeric=numeric_columns(df,profile)
    timestamp=profile.get('timestamp') if profile else None

    sensor=[column for column in numeric if 'temp' in str(column).lower()]
    histogram_column=sensor[0] if sensor else (numeric[0] if numeric else None)
    if histogram_column:
        column=histogram_column
        unit=_unit(column)
        fig=px.histogram(df,x=column,nbins=30,opacity=.85,color_discrete_sequence=[COLORS['primary']],
                         labels={column:f"{_title_label(column)} ({unit})" if unit else _title_label(column)})
        charts['sensor_histogram']=chart_html(fig,f"{_title_label(column)} Distribution",height=210)

    if timestamp and timestamp in df.columns and numeric:
        trend=df[[timestamp,numeric[0]]].copy()
        trend['_timestamp']=pd.to_datetime(trend[timestamp],errors='coerce')
        trend[numeric[0]]=pd.to_numeric(trend[numeric[0]],errors='coerce')
        trend=trend.dropna(subset=['_timestamp',numeric[0]]).sort_values('_timestamp')
        if not trend.empty:
            sensor_name=_title_label(numeric[0])
            unit=_unit(numeric[0])
            label=f'{sensor_name} ({unit})' if unit else sensor_name
            fig=px.line(trend,x='_timestamp',y=numeric[0],markers=True,
                        labels={'_timestamp':'Date / time',numeric[0]:label})
            charts['sensor_trend']=chart_html(fig,f'{sensor_name} Trend')

    return charts

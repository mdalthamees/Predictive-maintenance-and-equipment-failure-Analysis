from io import BytesIO
from datetime import datetime
from pathlib import Path

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from flask import current_app

from pptx import Presentation
from pptx.chart.data import CategoryChartData, XyChartData
from pptx.enum.chart import XL_CHART_TYPE
from pptx.util import Inches,Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.enum.shapes import MSO_SHAPE

from services.analytics_engine import analytics_summary
from services.equipment_health import calculate_dynamic_health
from services.weakness_detection import detect_machine_weaknesses
from services.smart_alerts import generate_alerts
from services.maintenance_engine_v2 import maintenance_recommendations
from ml.prediction_engine import load_engine


BLUE=RGBColor(40,120,181)
NAVY=RGBColor(38,55,70)
LIGHT_BLUE=RGBColor(231,240,247)
WHITE=RGBColor(255,255,255)
GREEN=RGBColor(46,157,120)
YELLOW=RGBColor(216,154,36)
RED=RGBColor(201,74,74)
GRAY=RGBColor(102,120,138)

SLIDE_TITLES=[
    'Project Title',
    'Dataset Overview',
    'Machine Health Analysis',
    'Sensor Analysis',
    'Machine Performance',
    'Failure Prediction',
    'Weakness Detection',
    'Smart Alert Analysis',
    'Maintenance Recommendations',
    'Conclusion'
]


def _set_background(slide):
    background=slide.background
    fill=background.fill
    fill.solid()
    fill.fore_color.rgb=WHITE


def _add_header(slide,slide_number,title):
    shape=slide.shapes.add_shape(MSO_SHAPE.RECTANGLE,0,0,Inches(13.333),Inches(.55))
    shape.fill.solid()
    shape.fill.fore_color.rgb=BLUE
    shape.line.fill.background()
    label=slide.shapes.add_textbox(Inches(.82),Inches(.55),Inches(11.4),Inches(.35))
    label.text='Project Title'
    label.text_frame.paragraphs[0].font.name='Arial'
    label.text_frame.paragraphs[0].font.size=Pt(12)
    label.text_frame.paragraphs[0].font.bold=True
    label.text_frame.paragraphs[0].font.color.rgb=WHITE
    title_shape=slide.shapes.add_textbox(Inches(.55),Inches(.10),Inches(11.8),Inches(.35))
    frame=title_shape.text_frame
    frame.clear()
    paragraph=frame.paragraphs[0]
    paragraph.text=title
    paragraph.font.name='Arial'
    paragraph.font.size=Pt(20)
    paragraph.font.bold=True
    paragraph.font.color.rgb=WHITE

    footer=slide.shapes.add_textbox(Inches(.55),Inches(7.13),Inches(12.2),Inches(.25))
    footer.text='Predictive Maintenance and Equipment Failure Analysis'
    footer.text_frame.paragraphs[0].font.name='Arial'
    footer.text_frame.paragraphs[0].font.size=Pt(8)
    footer.text_frame.paragraphs[0].font.color.rgb=GRAY
    number=slide.shapes.add_textbox(Inches(12.25),Inches(7.10),Inches(.50),Inches(.28))
    number.text=str(slide_number)
    number.text_frame.paragraphs[0].alignment=PP_ALIGN.RIGHT
    number.text_frame.paragraphs[0].font.name='Arial'
    number.text_frame.paragraphs[0].font.size=Pt(9)
    number.text_frame.paragraphs[0].font.bold=True
    number.text_frame.paragraphs[0].font.color.rgb=BLUE


def _add_title(slide,title,subtitle=None):
    title_shape=slide.shapes.add_textbox(Inches(.75),Inches(1.55),Inches(11.8),Inches(.9))
    title_frame=title_shape.text_frame
    title_frame.clear()
    paragraph=title_frame.paragraphs[0]
    paragraph.text=title
    paragraph.font.name='Arial'
    paragraph.font.size=Pt(34)
    paragraph.font.bold=True
    paragraph.font.color.rgb=NAVY
    if subtitle:
        sub=slide.shapes.add_textbox(Inches(.78),Inches(2.55),Inches(11.3),Inches(.5))
        sub.text=subtitle
        sub.text_frame.paragraphs[0].font.name='Arial'
        sub.text_frame.paragraphs[0].font.size=Pt(16)
        sub.text_frame.paragraphs[0].font.color.rgb=GRAY


def _add_kpis(slide,kpis,top=1.05,left=0.55,width=12.2,height=1.25):
    if not kpis:
        return
    gap=0.12
    card_width=(width-gap*(len(kpis)-1))/len(kpis)
    for index,(label,value) in enumerate(kpis):
        x=left+index*(card_width+gap)
        card=slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE,Inches(x),Inches(top),Inches(card_width),Inches(height))
        card.fill.solid()
        card.fill.fore_color.rgb=LIGHT_BLUE
        card.line.color.rgb=RGBColor(216,225,232)
        card_text=slide.shapes.add_textbox(Inches(x+.12),Inches(top+.12),Inches(card_width-.24),Inches(height-.18))
        frame=card_text.text_frame
        frame.clear()
        paragraph=frame.paragraphs[0]
        paragraph.text=str(value)
        paragraph.font.name='Arial'
        paragraph.font.size=Pt(22)
        paragraph.font.bold=True
        paragraph.font.color.rgb=BLUE
        paragraph.alignment=PP_ALIGN.CENTER
        label_p=frame.add_paragraph()
        label_p.text=label
        label_p.font.name='Arial'
        label_p.font.size=Pt(9)
        label_p.font.color.rgb=NAVY
        label_p.alignment=PP_ALIGN.CENTER


def _add_image_or_text(slide,fig,title,body=None):
    traces=list(fig.data)
    heatmap=next((trace for trace in traces if trace.type=='heatmap'),None)
    if heatmap is not None and heatmap.z is not None:
        x_values=list(heatmap.x) if heatmap.x is not None else []
        y_values=list(heatmap.y) if heatmap.y is not None else []
        matrix=[list(row) for row in heatmap.z]
        rows=[
            [y_values[index] if index<len(y_values) else index, *values]
            for index,values in enumerate(matrix)
        ]
        _add_table(
            slide,
            [title, *(str(value) for value in x_values)],
            rows,
            top=1.35,
            left=.75,
            width=11.85,
            max_rows=14,
        )
        return

    chart_type=None
    chart_data=None
    if traces and all(trace.type in {'bar','histogram'} for trace in traces):
        categories=[]
        series_values=[]
        series_names=[]
        if all(trace.type=='histogram' for trace in traces):
            for trace in traces:
                values=pd.to_numeric(pd.Series(trace.x),errors='coerce').dropna().to_numpy()
                if not len(values):
                    continue
                bins=min(max(int(trace.nbinsx or 20),1),20)
                counts,edges=np.histogram(values,bins=bins)
                categories=[f'{edges[index]:.2f}-{edges[index+1]:.2f}' for index in range(len(counts))]
                series_values.append(counts.tolist())
                series_names.append(trace.name or title)
            chart_type=XL_CHART_TYPE.COLUMN_CLUSTERED
        else:
            horizontal=traces[0].orientation=='h'
            for trace in traces:
                category_values=trace.y if horizontal else trace.x
                value_values=trace.x if horizontal else trace.y
                if category_values is None or value_values is None:
                    continue
                values=pd.to_numeric(pd.Series(value_values),errors='coerce')
                valid=values.notna()
                current_categories=[str(value) for value,keep in zip(category_values,valid) if keep]
                current_values=values.loc[valid].tolist()
                if not categories:
                    categories=current_categories
                elif current_categories!=categories:
                    continue
                series_values.append(current_values)
                series_names.append(trace.name or title)
            chart_type=XL_CHART_TYPE.BAR_CLUSTERED if horizontal else XL_CHART_TYPE.COLUMN_CLUSTERED
        if categories and series_values:
            chart_data=CategoryChartData()
            chart_data.categories=categories
            for name,values in zip(series_names,series_values):
                chart_data.add_series(name,values)
    elif traces and all(trace.type=='scatter' for trace in traces):
        xy_data=XyChartData()
        xy_series_count=0
        category_data=None
        category_values=None
        category_series_count=0
        for trace in traces:
            if trace.x is None or trace.y is None:
                continue
            x_values=pd.to_numeric(pd.Series(trace.x),errors='coerce')
            y_values=pd.to_numeric(pd.Series(trace.y),errors='coerce')
            valid_y=y_values.notna()
            valid_xy=x_values.notna() & valid_y
            if not valid_y.any():
                continue
            if valid_xy.sum()==valid_y.sum():
                series=xy_data.add_series(trace.name or title)
                xy_series_count+=1
                for x_value,y_value in zip(x_values[valid_xy],y_values[valid_xy]):
                    series.add_data_point(float(x_value),float(y_value))
            else:
                categories=[str(value) for value,keep in zip(trace.x,valid_y) if keep]
                values=y_values.loc[valid_y].tolist()
                if category_values is None:
                    category_values=categories
                    category_data=CategoryChartData()
                    category_data.categories=categories
                elif categories!=category_values:
                    continue
                category_data.add_series(trace.name or title,values)
                category_series_count+=1
        if xy_series_count:
            chart_data=xy_data
            chart_type=XL_CHART_TYPE.XY_SCATTER
        elif category_series_count:
            chart_data=category_data
            chart_type=XL_CHART_TYPE.LINE

    if chart_data is not None and chart_type is not None:
        chart=slide.shapes.add_chart(
            chart_type,
            Inches(.75),
            Inches(1.12),
            Inches(11.85),
            Inches(5.65),
            chart_data,
        ).chart
        chart.chart_style=10
        chart.has_title=True
        chart.chart_title.text_frame.text=title
        chart.has_legend=len(chart.series)>1
        return

    if traces:
        trace=traces[0]
        categories=trace.x if trace.x is not None else []
        values=trace.y if trace.y is not None else []
        rows=[(str(category),str(value)) for category,value in zip(categories,values)]
        if rows:
            _add_table(slide,['Category','Value'],rows,top=1.35,left=.75,width=11.85,max_rows=14)
            return

    else:
        box=slide.shapes.add_textbox(Inches(.75),Inches(1.35),Inches(11.8),Inches(5.2))
        frame=box.text_frame
        frame.clear()
        paragraph=frame.paragraphs[0]
        paragraph.text=body or f'{title} was not available for the current dataset.'
        paragraph.font.name='Arial'
        paragraph.font.size=Pt(18)
        paragraph.font.color.rgb=NAVY
        return

    box=slide.shapes.add_textbox(Inches(.75),Inches(1.35),Inches(11.8),Inches(5.2))
    frame=box.text_frame
    frame.clear()
    paragraph=frame.paragraphs[0]
    paragraph.text=body or f'{title} data could not be represented as a PowerPoint chart.'
    paragraph.font.name='Arial'
    paragraph.font.size=Pt(18)
    paragraph.font.color.rgb=NAVY


def _add_table(slide,headers,rows,top=2.35,left=.55,width=12.2,max_rows=12):
    if not rows:
        return
    max_rows=min(max_rows,len(rows)+1)
    table_shape=slide.shapes.add_table(max_rows,len(headers),Inches(left),Inches(top),Inches(width),Inches(4.55))
    table=table_shape.table
    col_width=width/len(headers)
    for index,width_value in enumerate(table.columns):
        width_value.width=Inches(col_width)
    for column_index,header in enumerate(headers):
        cell=table.cell(0,column_index)
        cell.text=str(header)
        cell.fill.solid()
        cell.fill.fore_color.rgb=BLUE
        cell.text_frame.paragraphs[0].font.name='Arial'
        cell.text_frame.paragraphs[0].font.size=Pt(9)
        cell.text_frame.paragraphs[0].font.bold=True
        cell.text_frame.paragraphs[0].font.color.rgb=WHITE
    for row_index,row in enumerate(rows[:max_rows-1],start=1):
        for column_index,value in enumerate(row[:len(headers)]):
            cell=table.cell(row_index,column_index)
            cell.text=str(value)
            cell.fill.solid()
            cell.fill.fore_color.rgb=WHITE if row_index%2 else LIGHT_BLUE
            cell.text_frame.paragraphs[0].font.name='Arial'
            cell.text_frame.paragraphs[0].font.size=Pt(8)
            cell.text_frame.paragraphs[0].font.color.rgb=NAVY


def _machine_name(profile,df,row):
    machine_id=row.get(profile.get('machine_id')) if profile.get('machine_id') else None
    machine_name=profile.get('machine_name')
    if machine_name and machine_name in df.columns and machine_id is not None:
        group=df[df[profile['machine_id']].astype(str)==str(machine_id)]
        names=group[machine_name].dropna().astype(str).unique().tolist()
        if len(names)==1:
            return names[0]
    return str(machine_id) if machine_id is not None else 'Unknown'


def generate_project_pptx(df,profile,active,report_type='Complete Project Report',machine_value=None):
    report_type=report_type or 'Complete Project Report'
    if machine_value:
        machine_id=profile.get('machine_id')
        if machine_id and machine_id in df.columns:
            df=df[df[machine_id].astype(str)==str(machine_value)].copy()

    summary=analytics_summary(df,profile)
    health_rows,_=calculate_dynamic_health(df,profile)
    weaknesses=detect_machine_weaknesses(df,profile)
    alerts=[]
    engine_path=None
    if active.get('id'):
        engine_path=Path(current_app.config['PROCESSED_FOLDER'])/active['id']/'prediction_engine.joblib'
        alerts=generate_alerts(df,profile,engine_path)
    else:
        alerts=generate_alerts(df,profile,None)
    local_updates=[]
    maintenance_path=None
    if active.get('id'):
        maintenance_path=Path(current_app.config['PROCESSED_FOLDER'])/active['id']/'maintenance_status.csv'
        if maintenance_path.exists():
            local_updates=pd.read_csv(maintenance_path).to_dict('records')
    maintenance=maintenance_recommendations(df,profile,engine_path if engine_path and engine_path.exists() else None,local_updates)

    artifact=None
    if active.get('id'):
        artifact_path=Path(current_app.config['PROCESSED_FOLDER'])/active['id']/'prediction_engine.joblib'
        if artifact_path.exists():
            try:
                artifact=load_engine(artifact_path)
            except Exception:
                artifact=None

    generated=datetime.now()
    presentation=Presentation()
    presentation.slide_width=Inches(13.333)
    presentation.slide_height=Inches(7.5)
    presentation.core_properties.title=f'{report_type} - Predictive Maintenance'
    presentation.core_properties.subject='Industrial analytics report generated from the active dataset'
    presentation.core_properties.author='Predictive Maintenance Application'
    presentation.core_properties.comments='Generated from real uploaded dataset values and available model outputs.'

    # 1. Project Title
    slide=presentation.slides.add_slide(presentation.slide_layouts[6])
    _set_background(slide)
    shape=slide.shapes.add_shape(MSO_SHAPE.RECTANGLE,0,0,Inches(13.333),Inches(7.5))
    shape.fill.solid()
    shape.fill.fore_color.rgb=BLUE
    shape.line.fill.background()
    title=slide.shapes.add_textbox(Inches(.8),Inches(1.85),Inches(11.7),Inches(1.2))
    title.text='Predictive Maintenance\nand Equipment Failure Analysis'
    title.text_frame.paragraphs[0].alignment=PP_ALIGN.LEFT
    title.text_frame.paragraphs[0].font.name='Arial'
    title.text_frame.paragraphs[0].font.size=Pt(32)
    title.text_frame.paragraphs[0].font.bold=True
    title.text_frame.paragraphs[0].font.color.rgb=WHITE
    sub=slide.shapes.add_textbox(Inches(.82),Inches(3.25),Inches(11.4),Inches(.9))
    sub.text=f'{report_type}\nDataset: {active["filename"]}\nGenerated: {generated.strftime("%Y-%m-%d %H:%M")}'
    sub.text_frame.paragraphs[0].font.name='Arial'
    sub.text_frame.paragraphs[0].font.size=Pt(16)
    sub.text_frame.paragraphs[0].font.color.rgb=WHITE
    number=slide.shapes.add_textbox(Inches(12.25),Inches(7.10),Inches(.5),Inches(.25))
    number.text='1'
    number.text_frame.paragraphs[0].alignment=PP_ALIGN.RIGHT
    number.text_frame.paragraphs[0].font.color.rgb=WHITE

    # 2. Dataset Overview
    slide=presentation.slides.add_slide(presentation.slide_layouts[6])
    _set_background(slide); _add_header(slide,2,SLIDE_TITLES[1])
    _add_kpis(slide,[('Total Rows',len(df)),('Columns',len(df.columns)),
                     ('Machines',summary['total_equipment']),('Missing Cells',int(df.isna().sum().sum())),
                     ('Duplicate Records',int(df.duplicated().sum()))])
    details=[
        ('Active dataset',active['filename']),
        ('Report type',report_type),
        ('Report date',generated.strftime('%Y-%m-%d')),
        ('Machine ID column',profile.get('machine_id') or 'Not detected'),
        ('Machine name column',profile.get('machine_name') or 'Not detected'),
        ('Timestamp column',profile.get('timestamp') or 'Not detected'),
        ('Failure target',profile.get('failure_target') or 'Not detected'),
        ('Sensor parameters',', '.join(profile.get('sensor_columns',[])[:8]) or 'Not detected')
    ]
    _add_table(slide,['Dataset Detail','Value'],[(a,b) for a,b in details],top=2.55,max_rows=9)

    # 3. Machine Health Analysis
    slide=presentation.slides.add_slide(presentation.slide_layouts[6])
    _set_background(slide); _add_header(slide,3,SLIDE_TITLES[2])
    if health_rows:
        health_frame=pd.DataFrame(health_rows)
        fig=px.bar(health_frame,x='machine_name',y='health_score',color='status',
                   color_discrete_map={'Green':'#2E9D78','Yellow':'#D89A24','Red':'#C94A4A'},
                   range_y=[0,100],text='health_score',
                   labels={'machine_name':'Machine','health_score':'Health score'})
        _add_image_or_text(slide,fig,'Machine Health Analysis')
    else:
        box=slide.shapes.add_textbox(Inches(.75),Inches(1.35),Inches(11.8),Inches(5.2))
        box.text='No machine ID was detected. Health analysis was not calculated.'
        box.text_frame.paragraphs[0].font.size=Pt(18)

    # 4. Sensor Analysis
    slide=presentation.slides.add_slide(presentation.slide_layouts[6])
    _set_background(slide); _add_header(slide,4,SLIDE_TITLES[3])
    numeric=[column for column in profile.get('sensor_columns',[]) if column in df.columns and pd.api.types.is_numeric_dtype(df[column])]
    timestamp=profile.get('timestamp')
    if timestamp and timestamp in df.columns and numeric:
        trend=df[[timestamp,numeric[0]]].copy()
        trend['_time']=pd.to_datetime(trend[timestamp],errors='coerce')
        trend[numeric[0]]=pd.to_numeric(trend[numeric[0]],errors='coerce')
        trend=trend.dropna(subset=['_time',numeric[0]])
        if not trend.empty:
            fig=px.line(trend,x='_time',y=numeric[0],markers=True,
                        labels={'_time':'Timestamp',numeric[0]:numeric[0]})
            _add_image_or_text(slide,fig,'Sensor Analysis')
        else:
            slide.shapes.add_textbox(Inches(.75),Inches(1.35),Inches(11.8),Inches(5)).text='No valid timestamp/sensor values were available.'
    elif numeric:
        fig=px.histogram(df,x=numeric[0],nbins=30,labels={numeric[0]:numeric[0]})
        _add_image_or_text(slide,fig,'Sensor Analysis')
    else:
        slide.shapes.add_textbox(Inches(.75),Inches(1.35),Inches(11.8),Inches(5)).text='No numerical sensor parameters were detected.'

    # 5. Machine Performance
    slide=presentation.slides.add_slide(presentation.slide_layouts[6])
    _set_background(slide); _add_header(slide,5,SLIDE_TITLES[4])
    if health_rows:
        frame=pd.DataFrame(health_rows)
        fig=px.bar(frame,x='machine_name',y='health_score',color='health_score',
                   color_continuous_scale=['#C94A4A','#D89A24','#2E9D78'],
                   range_y=[0,100],text='health_score',
                   labels={'machine_name':'Machine','health_score':'Health score'})
        _add_image_or_text(slide,fig,'Machine Performance')
    else:
        slide.shapes.add_textbox(Inches(.75),Inches(1.35),Inches(11.8),Inches(5)).text='No machine-wise performance values were available.'

    # 6. Failure Prediction
    slide=presentation.slides.add_slide(presentation.slide_layouts[6])
    _set_background(slide); _add_header(slide,6,SLIDE_TITLES[5])
    model_chart=None
    if artifact:
        if artifact.get('mode')=='supervised':
            cm=artifact.get('confusion_matrix')
            if cm:
                fig=go.Figure(go.Heatmap(z=cm,x=['Predicted Normal','Predicted Failure'],
                                         y=['Actual Normal','Actual Failure'],colorscale='Blues',
                                         text=cm,texttemplate='%{text}',hovertemplate='%{y} / %{x}: %{z}<extra></extra>'))
                model_chart=fig
            best=artifact.get('best')
            if best:
                _add_kpis(slide,[('Selected Model',best.get('model','—')),
                                 ('Accuracy',best.get('accuracy','—')),
                                 ('Precision',best.get('precision','—')),
                                 ('Recall',best.get('recall','—')),
                                 ('F1',best.get('f1','—')),
                                 ('ROC-AUC',best.get('roc_auc','—'))],top=1.0,height=1.15)
        else:
            comparison=artifact.get('comparison',[])
            anomalies=sum(row.get('anomalies',0) for row in comparison if 'anomalies' in row)
            _add_kpis(slide,[('Mode','Anomaly'),('Anomalies',anomalies),
                             ('Records',len(df))],top=1.0,height=1.15)
    if model_chart:
        _add_image_or_text(slide,model_chart,'Failure Prediction')
    elif artifact is None:
        box=slide.shapes.add_textbox(Inches(.75),Inches(1.35),Inches(11.8),Inches(5))
        box.text='No trained model artifact is available for the active dataset. No classification or anomaly result is fabricated.'
        box.text_frame.paragraphs[0].font.size=Pt(18)
        box.text_frame.paragraphs[0].font.color.rgb=NAVY

    # 7. Weakness Detection
    slide=presentation.slides.add_slide(presentation.slide_layouts[6])
    _set_background(slide); _add_header(slide,7,SLIDE_TITLES[6])
    if weaknesses:
        frame=pd.DataFrame(weaknesses)
        fig=px.bar(frame,x='actual_value',y='sensor_label',color='severity',orientation='h',
                   color_discrete_map={'High':'#C94A4A','Medium':'#D89A24','Low':'#2878B5'},
                   hover_data=['machine_name','reference','reason','action'],
                   labels={'actual_value':'Actual reading','sensor_label':'Sensor'})
        _add_image_or_text(slide,fig,'Weakness Detection')
    else:
        box=slide.shapes.add_textbox(Inches(.75),Inches(1.35),Inches(11.8),Inches(5))
        box.text='No statistical sensor weaknesses were detected from the active dataset.'
        box.text_frame.paragraphs[0].font.size=Pt(18)

    # 8. Smart Alert Analysis
    slide=presentation.slides.add_slide(presentation.slide_layouts[6])
    _set_background(slide); _add_header(slide,8,SLIDE_TITLES[7])
    if alerts:
        frame=pd.DataFrame(alerts)
        counts=frame.groupby('severity',as_index=False).size()
        fig=px.bar(counts,x='severity',y='size',color='severity',
                   category_orders={'severity':['Red','Yellow','Green']},
                   color_discrete_map={'Red':'#C94A4A','Yellow':'#D89A24','Green':'#2E9D78'},
                   text='size',labels={'severity':'Severity','size':'Alert count'})
        _add_image_or_text(slide,fig,'Smart Alert Analysis')
    else:
        box=slide.shapes.add_textbox(Inches(.75),Inches(1.35),Inches(11.8),Inches(5))
        box.text='No active alerts were generated from the available data.'
        box.text_frame.paragraphs[0].font.size=Pt(18)

    # 9. Maintenance Recommendations
    slide=presentation.slides.add_slide(presentation.slide_layouts[6])
    _set_background(slide); _add_header(slide,9,SLIDE_TITLES[8])
    if maintenance:
        frame=pd.DataFrame(maintenance)
        counts=frame.groupby('priority',as_index=False).size()
        fig=px.bar(counts,x='priority',y='size',color='priority',
                   category_orders={'priority':['Critical','High','Medium','Low']},
                   color_discrete_map={'Critical':'#C94A4A','High':'#D89A24','Medium':'#2878B5','Low':'#2E9D78'},
                   text='size',labels={'priority':'Priority','size':'Machine count'})
        _add_image_or_text(slide,fig,'Maintenance Recommendations')
    else:
        box=slide.shapes.add_textbox(Inches(.75),Inches(1.35),Inches(11.8),Inches(5))
        box.text='No machine-wise maintenance recommendations could be calculated.'
        box.text_frame.paragraphs[0].font.size=Pt(18)

    # 10. Conclusion
    slide=presentation.slides.add_slide(presentation.slide_layouts[6])
    _set_background(slide); _add_header(slide,10,SLIDE_TITLES[9])
    red_health=sum(row['status']=='Red' for row in health_rows)
    yellow_health=sum(row['status']=='Yellow' for row in health_rows)
    green_health=sum(row['status']=='Green' for row in health_rows)
    _add_kpis(slide,[('Green',green_health),('Yellow',yellow_health),('Red',red_health),
                     ('Weaknesses',len(weaknesses)),('Active Alerts',len(alerts)),
                     ('Maintenance Items',len(maintenance))],top=1.15,height=1.25)
    conclusion=[
        f'The report is generated from {len(df)} records and {len(df.columns)} columns.',
        f'Machine coverage: {summary["total_equipment"] if summary["total_equipment"] else "not detected"}.',
        f'Sensor weaknesses: {len(weaknesses)}.',
        f'Maintenance priorities were derived only from available labels, sensors, model estimates, and supplied schedule fields.'
    ]
    box=slide.shapes.add_textbox(Inches(.85),Inches(3.0),Inches(11.6),Inches(2.8))
    frame=box.text_frame
    frame.clear()
    for index,text in enumerate(conclusion):
        paragraph=frame.paragraphs[0] if index==0 else frame.add_paragraph()
        paragraph.text='• '+text
        paragraph.font.name='Arial'
        paragraph.font.size=Pt(17)
        paragraph.font.color.rgb=NAVY
        paragraph.space_after=Pt(10)

    output=BytesIO()
    presentation.save(output)
    output.seek(0)
    return output

from flask import Blueprint,render_template,current_app,send_file
from services.data_loader import read_sample
from services.analytics_engine import analytics_summary
from io import BytesIO
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from openpyxl import Workbook
from openpyxl.styles import Font,PatternFill
from services.active_dataset import get_active_dataset
from flask import request
from services.column_detection import detect_column_profile
from services.powerpoint_report import generate_project_pptx
bp=Blueprint('reports',__name__)
@bp.get('/reports')
def reports():
 df,active=get_active_dataset()
 profile=active.get('profile') or detect_column_profile(df)
 machines=[]
 machine_id=profile.get('machine_id')
 if machine_id and machine_id in df.columns:
  machine_name=profile.get('machine_name')
  for value in df[machine_id].dropna().drop_duplicates():
   label=str(value)
   if machine_name and machine_name in df.columns:
    names=df[df[machine_id].astype(str)==str(value)][machine_name].dropna().astype(str).unique().tolist()
    if len(names)==1:
     label=f'{names[0]} ({value})'
   machines.append({'value':str(value),'label':label})
 return render_template('reports.html',page='Reports & Insights',machines=machines)
@bp.get('/reports/pdf')
def pdf_report():
 df,active=get_active_dataset(); s=analytics_summary(df); b=BytesIO(); doc=SimpleDocTemplate(b,pagesize=A4); st=getSampleStyleSheet(); source='Uploaded dataset: '+active['filename'] if active['uploaded'] else 'Synthetic demo dataset — not factory measurements.'; story=[Paragraph('Predictive Maintenance Report',st['Title']),Paragraph(source,st['Normal']),Spacer(1,16),Table([['Metric','Value'],['Rows',s['rows']],['Equipment IDs',s['total_equipment']],['Failure records',s['failure_records']],['Failure rate (%)',s['failure_rate']],['Total downtime (hours)',s['total_downtime']]])]; doc.build(story); b.seek(0); return send_file(b,as_attachment=True,download_name='predictive_maintenance_report.pdf',mimetype='application/pdf')
@bp.get('/reports/excel')
def excel_report():
 df,active=get_active_dataset(); s=analytics_summary(df); b=BytesIO(); wb=Workbook(); ws=wb.active; ws.title='Executive Summary'; ws.append(['Source',active['filename']]); ws.append(['Metric','Value'])
 for row in [('Rows',s['rows']),('Equipment IDs',s['total_equipment']),('Failure records',s['failure_records']),('Failure rate (%)',s['failure_rate']),('Total downtime (hours)',s['total_downtime'])]: ws.append(row)
 for c in ws[1]: c.font=Font(bold=True,color='FFFFFF'); c.fill=PatternFill('solid',fgColor='142338')
 raw=wb.create_sheet('Raw Data')
 for row in [list(df.columns)]+df.astype(object).where(df.notna(),None).values.tolist(): raw.append(row)
 raw.freeze_panes='A2'; raw.auto_filter.ref=raw.dimensions
 for sh in wb:
  for col in sh.columns:
   letter=col[0].column_letter; sh.column_dimensions[letter].width=min(28,max(12,max(len(str(c.value or '')) for c in col)+2))
 wb.save(b); b.seek(0); return send_file(b,as_attachment=True,download_name='predictive_maintenance_report.xlsx',mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')

@bp.route('/reports/powerpoint',methods=['GET','POST'])
def powerpoint_report():
 df,active=get_active_dataset()
 profile=active.get('profile') or detect_column_profile(df)
 report_type=request.values.get('report_type','Complete Project Report')
 allowed_types={
  'Complete Project Report',
  'Machine-wise Report',
  'Equipment Health Report',
  'Failure Analysis Report'
 }
 if report_type not in allowed_types:
  report_type='Complete Project Report'
 machine_value=request.values.get('machine') or None
 if report_type!='Machine-wise Report':
  machine_value=None
 output=generate_project_pptx(df,profile,active,report_type,machine_value)
 safe_type=report_type.lower().replace(' ','_').replace('-','')
 return send_file(output,as_attachment=True,
                  download_name=f'predictive_maintenance_{safe_type}.pptx',
                  mimetype='application/vnd.openxmlformats-officedocument.presentationml.presentation')

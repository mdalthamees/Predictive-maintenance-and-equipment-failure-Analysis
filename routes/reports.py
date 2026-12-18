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
bp=Blueprint('reports',__name__)
@bp.get('/reports')
def reports(): return render_template('reports.html',page='Reports & Insights')
@bp.get('/reports/pdf')
def pdf_report():
 df=read_sample(current_app.config['SAMPLE_DATA']); s=analytics_summary(df); b=BytesIO(); doc=SimpleDocTemplate(b,pagesize=A4); st=getSampleStyleSheet(); story=[Paragraph('Predictive Maintenance Report',st['Title']),Paragraph('Synthetic demo dataset — not factory measurements.',st['Normal']),Spacer(1,16),Table([['Metric','Value'],['Rows',s['rows']],['Equipment IDs',s['total_equipment']],['Failure records',s['failure_records']],['Failure rate (%)',s['failure_rate']],['Total downtime (hours)',s['total_downtime']]])]; doc.build(story); b.seek(0); return send_file(b,as_attachment=True,download_name='predictive_maintenance_report.pdf',mimetype='application/pdf')
@bp.get('/reports/excel')
def excel_report():
 df=read_sample(current_app.config['SAMPLE_DATA']); s=analytics_summary(df); b=BytesIO(); wb=Workbook(); ws=wb.active; ws.title='Executive Summary'; ws.append(['Metric','Value'])
 for row in [('Rows',s['rows']),('Equipment IDs',s['total_equipment']),('Failure records',s['failure_records']),('Failure rate (%)',s['failure_rate']),('Total downtime (hours)',s['total_downtime'])]: ws.append(row)
 for c in ws[1]: c.font=Font(bold=True,color='FFFFFF'); c.fill=PatternFill('solid',fgColor='142338')
 raw=wb.create_sheet('Raw Data')
 for row in [list(df.columns)]+df.astype(object).where(df.notna(),None).values.tolist(): raw.append(row)
 raw.freeze_panes='A2'; raw.auto_filter.ref=raw.dimensions
 for sh in wb:
  for col in sh.columns:
   letter=col[0].column_letter; sh.column_dimensions[letter].width=min(28,max(12,max(len(str(c.value or '')) for c in col)+2))
 wb.save(b); b.seek(0); return send_file(b,as_attachment=True,download_name='predictive_maintenance_report.xlsx',mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')

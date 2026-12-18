from flask import Blueprint,render_template,current_app
from services.data_loader import read_sample
from services.analytics_engine import analytics_summary,health_table
from services.equipment_health import calculate_health
bp=Blueprint('equipment',__name__)
@bp.get('/equipment')
def equipment():
 df=read_sample(current_app.config['SAMPLE_DATA']); rows,note=calculate_health(df)
 return render_template('equipment.html',page='Equipment Health',summary=analytics_summary(df),rows=rows,note=note)

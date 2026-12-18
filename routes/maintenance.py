from flask import Blueprint,render_template,request,redirect,url_for,flash,current_app
from pathlib import Path
import pandas as pd
from services.data_loader import read_sample
from services.maintenance_engine import recommendations
bp=Blueprint('maintenance',__name__)
@bp.route('/maintenance',methods=['GET','POST'])
def maintenance():
 path=Path(current_app.config['PROCESSED_FOLDER'])/'maintenance_status.csv'; path.parent.mkdir(parents=True,exist_ok=True)
 if request.method=='POST':
  pd.DataFrame([{'machine_id':request.form.get('machine_id'),'status':request.form.get('status'),'planned_date':request.form.get('planned_date'),'notes':request.form.get('notes','')}]).to_csv(path,mode='a',header=not path.exists(),index=False)
  flash('Maintenance update saved to local CSV. Serverless deployments may not retain this file.','success'); return redirect(url_for('maintenance.maintenance'))
 df=read_sample(current_app.config['SAMPLE_DATA']); rows=recommendations(df)
 if path.exists(): updates=pd.read_csv(path).to_dict('records')
 else: updates=[]
 return render_template('maintenance.html',page='Maintenance Plan',rows=rows,updates=updates)

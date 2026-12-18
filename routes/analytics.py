from flask import Blueprint,render_template,current_app,request,redirect,url_for,flash,send_file
from werkzeug.utils import secure_filename
from pathlib import Path
import pandas as pd
from services.data_loader import read_sample,load_frame,detect_columns
from services.data_validator import validate_data
from services.data_cleaner import clean_data
from services.analytics_engine import analytics_summary
bp=Blueprint('analytics',__name__)
@bp.route('/analytics',methods=['GET','POST'])
def analytics():
 df=read_sample(current_app.config['SAMPLE_DATA']); validation=None; cleaned=None; log=[]; error=None
 if request.method=='POST':
  f=request.files.get('dataset')
  if not f or not f.filename: error='Choose a CSV or Excel file.'
  elif Path(f.filename).suffix.lower() not in {'.csv','.xlsx','.xlsm'}: error='Unsupported file type.'
  else:
   name=secure_filename(f.filename); path=Path(current_app.config['UPLOAD_FOLDER']); path.mkdir(parents=True,exist_ok=True); saved=path/name; f.save(saved)
   try:
    df=load_frame(saved,request.form.get('sheet') or 0); validation=validate_data(df); cleaned,log=clean_data(df)
    cleaned.to_csv(Path(current_app.config['PROCESSED_FOLDER'])/'cleaned.csv',index=False)
   except Exception as e: error=str(e)
 return render_template('analytics.html',page='Analytics',summary=analytics_summary(df),validation=validation,cleaned=cleaned.head(20).to_dict('records') if cleaned is not None else None,log=log,error=error,columns=list(df.columns),demo=True)

@bp.get('/analytics/download/csv')
def download_cleaned_csv():
 path=Path(current_app.config['PROCESSED_FOLDER'])/'cleaned.csv'
 if not path.exists(): return 'No cleaned upload is available in this runtime. Upload a file first.',404
 return send_file(path,as_attachment=True,download_name='cleaned_dataset.csv',mimetype='text/csv')
@bp.get('/analytics/download/excel')
def download_cleaned_excel():
 path=Path(current_app.config['PROCESSED_FOLDER'])/'cleaned.csv'
 if not path.exists(): return 'No cleaned upload is available in this runtime. Upload a file first.',404
 df=pd.read_csv(path); target=Path(current_app.config['PROCESSED_FOLDER'])/'cleaned.xlsx'; df.to_excel(target,index=False)
 return send_file(target,as_attachment=True,download_name='cleaned_dataset.xlsx',mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')

from flask import Blueprint,render_template,current_app,request,send_file,session,redirect,url_for
from werkzeug.utils import secure_filename
from pathlib import Path
import pandas as pd
from services.data_loader import load_frame
from services.data_validator import validate_data
from services.data_cleaner import clean_data
from services.analytics_engine import analytics_summary
from services.active_dataset import get_active_dataset,set_active_dataset
import uuid
import json
from services.column_detection import detect_column_profile,apply_manual_mapping
bp=Blueprint('analytics',__name__)
@bp.route('/analytics',methods=['GET','POST'])
def analytics():
 df,active=get_active_dataset(); validation=None; cleaned=None; log=[]; error=None
 if request.method=='POST':
  if request.form.get('action')=='save_mapping':
   profile=active.get('profile') or detect_column_profile(df)
   manual={
    'machine_id':request.form.get('machine_id') or None,
    'machine_name':request.form.get('machine_name') or None,
    'timestamp':request.form.get('timestamp') or None,
    'failure_target':request.form.get('failure_target') or None,
    'sensor_columns':request.form.getlist('sensor_columns')
   }
   profile=apply_manual_mapping(df,profile,manual)
   if active['id']:
    profile_file=Path(current_app.config['PROCESSED_FOLDER'])/active['id']/'column_profile.json'
    profile_file.write_text(json.dumps(profile,ensure_ascii=False),encoding='utf-8')
   active['profile']=profile
   return redirect(url_for('analytics.analytics'))
  f=request.files.get('dataset')
  if not f or not f.filename: error='Choose a CSV or Excel file.'
  elif Path(f.filename).suffix.lower() not in {'.csv','.xlsx','.xlsm','.xls'}: error='Unsupported file type.'
  else:
   name=secure_filename(f.filename); path=Path(current_app.config['UPLOAD_FOLDER']); path.mkdir(parents=True,exist_ok=True); saved=path/name; f.save(saved)
   try:
    sheet=request.form.get('sheet','0')
    try: sheet=int(sheet)
    except (TypeError,ValueError): sheet=sheet
    df=load_frame(saved,sheet)
    validation=validate_data(df)
    cleaning_submitted=request.form.get('cleaning_options_submitted')=='1'
    options={
     'remove_duplicates':request.form.get('remove_duplicates')=='on' if cleaning_submitted else True,
     'fill_numeric_median':request.form.get('fill_numeric')=='on' if cleaning_submitted else True,
     'fill_categorical':request.form.get('fill_categorical')=='on' if cleaning_submitted else True,
     'drop_missing_rows':request.form.get('drop_missing_rows')=='on' if cleaning_submitted else False,
     'parse_dates':request.form.get('parse_dates')=='on' if cleaning_submitted else True
    }
    cleaned,log=clean_data(df,options)
    dataset_id=str(uuid.uuid4())
    processed=Path(current_app.config['PROCESSED_FOLDER'])/dataset_id
    processed.mkdir(parents=True,exist_ok=True)
    df.to_csv(processed/'source.csv',index=False)
    cleaned.to_csv(processed/'cleaned.csv',index=False)
    profile=detect_column_profile(df)
    (processed/'column_profile.json').write_text(json.dumps(profile,ensure_ascii=False),encoding='utf-8')
    set_active_dataset(dataset_id,name)
    active={'id':dataset_id,'filename':name,'uploaded':True,'profile':profile}
   except Exception as e: error=str(e)
 if active.get('profile') is None:
  active['profile']=detect_column_profile(df)
 profile=active['profile']
 preview=cleaned if cleaned is not None else df
 if validation is None:
  validation=validate_data(df)
 machine_filter=request.args.get('machine')
 if machine_filter:
  preview=preview[preview[profile['machine_id']].astype(str)==str(machine_filter)].copy() if profile.get('machine_id') in preview.columns else preview
 from services.column_detection import get_unique_machines
 machines=get_unique_machines(df,profile)
 return render_template('analytics.html',page='Analytics',summary=analytics_summary(df),validation=validation,cleaned=preview.head(20).to_dict('records'),preview_columns=list(preview.columns),log=log,error=error,columns=list(df.columns),active=active,profile=profile,machines=machines,demo=True)

@bp.get('/analytics/download/csv')
def download_cleaned_csv():
 dataset_id=session.get('active_dataset_id')
 path=Path(current_app.config['PROCESSED_FOLDER'])/dataset_id/'cleaned.csv' if dataset_id else Path(current_app.config['PROCESSED_FOLDER'])/'cleaned.csv'
 if not path.exists(): return 'No cleaned upload is available in this runtime. Upload a file first.',404
 return send_file(path,as_attachment=True,download_name='cleaned_dataset.csv',mimetype='text/csv')
@bp.get('/analytics/download/excel')
def download_cleaned_excel():
 dataset_id=session.get('active_dataset_id')
 path=Path(current_app.config['PROCESSED_FOLDER'])/dataset_id/'cleaned.csv' if dataset_id else Path(current_app.config['PROCESSED_FOLDER'])/'cleaned.csv'
 if not path.exists(): return 'No cleaned upload is available in this runtime. Upload a file first.',404
 df=pd.read_csv(path)
 target=path.parent/'cleaned.xlsx'
 df.to_excel(target,index=False)
 return send_file(target,as_attachment=True,download_name='cleaned_dataset.xlsx',mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')

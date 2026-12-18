from flask import Blueprint,render_template,request,current_app,flash,redirect,url_for
from services.data_loader import read_sample,load_frame
from ml.failure_prediction import train_compare
bp=Blueprint('prediction',__name__)
@bp.route('/prediction',methods=['GET','POST'])
def prediction():
 df=read_sample(current_app.config['SAMPLE_DATA']); result=None; error=None
 if request.method=='POST':
  try: result=train_compare(df,request.form.get('target') or None)
  except Exception as e: error=str(e)
 return render_template('prediction.html',page='Failure Prediction',result=result,error=error)

from flask import Blueprint,render_template,request,current_app,session
from pathlib import Path
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from sklearn.metrics import roc_curve,auc
from sklearn.metrics import silhouette_score
from services.active_dataset import get_active_dataset
from services.column_detection import detect_column_profile,filter_by_machine
from ml.prediction_engine import load_engine,train_dynamic,dashboard_targets,save_engine


bp=Blueprint('model_performance',__name__)


def chart(fig,title):
    fig.update_layout(template='plotly_white',title=title,height=350,paper_bgcolor='rgba(255,255,255,0)',
                      font={'family':'DM Sans, Arial','color':'#263746'},
                      margin={'l':55,'r':20,'t':55,'b':45},hovermode='closest')
    return fig.to_html(full_html=False,include_plotlyjs='cdn',
                       config={'displaylogo':False,'responsive':True,'scrollZoom':True,
                               'modeBarButtonsToRemove':['lasso2d','select2d']})


@bp.route('/model-performance',methods=['GET','POST'])
def model_performance():
    df,active=get_active_dataset()
    profile=active.get('profile') or detect_column_profile(df)
    machine=request.values.get('machine','')
    df=filter_by_machine(df,profile,machine)
    engine_path=Path(current_app.config['PROCESSED_FOLDER'])/active['id']/'prediction_engine.joblib' if active['id'] else None
    result=None
    error=None
    selected_target=request.values.get('target',session.get('prediction_target',''))
    binary_targets,regression_targets=dashboard_targets(df,profile)
    target_columns=binary_targets+regression_targets

    if request.method=='POST':
        target=request.form.get('target','').strip()
        try:
            result=train_dynamic(df,target,profile,engine_path,machine)
            selected_target=result.get('target') or ''
            session['prediction_target']=selected_target
            session['prediction_mode']=result.get('mode','unsupervised')
            session['prediction_result']={
                'status':'trained','target':selected_target,'mode':session['prediction_mode'],
                'best':result.get('best'),'comparison':result.get('comparison',[]),
                'training_rows':result.get('training_rows'),'evaluation_rows':result.get('evaluation_rows'),
                'machine_filter':machine
            }
            session['prediction_dataset_id']=active.get('id')
            if engine_path and result.get('artifact'):
                result['artifact']['machine_filter']=machine or ''
                save_engine(engine_path,result['artifact'])
        except Exception as exc:
            error=f'Could not train a model for the selected machine slice: {exc}'
    elif engine_path and engine_path.exists():
        try:
            artifact=load_engine(engine_path)
            if artifact.get('machine_filter','')!=(machine or ''):
                raise ValueError('Stored model belongs to a different machine filter.')
            result={
                'status':'trained',
                'mode':artifact.get('mode','unknown'),
                'target':artifact.get('target'),
                'best':artifact.get('best'),
                'comparison':artifact.get('comparison',[]),
                'confusion_matrix':artifact.get('confusion_matrix'),
                'feature_columns':artifact.get('feature_columns',[]),
                'split_method':artifact.get('split_method','Previously stored engine'),
                'training_rows':artifact.get('training_rows'),
                'evaluation_rows':artifact.get('evaluation_rows'),
                'predictions':artifact.get('predictions'),
                'probabilities':artifact.get('probabilities'),
                'y_test':artifact.get('y_test'),
                'actual':artifact.get('actual'),
                'anomaly_rows':artifact.get('anomaly_rows',[]),
                'explanations':artifact.get('explanations',[]),
                'artifact':artifact
            }
            pipeline=artifact.get('pipeline')
            if pipeline is not None:
                model=pipeline.named_steps.get('model')
                preprocessor=pipeline.named_steps.get('preprocessor')
                names=None
                try:
                    names=preprocessor.get_feature_names_out()
                except Exception:
                    names=artifact.get('feature_columns',[])
                values=None
                if hasattr(model,'feature_importances_'):
                    values=model.feature_importances_
                elif hasattr(model,'coef_'):
                    values=np.abs(np.asarray(model.coef_).reshape(-1))
                if values is not None:
                    result['explanations']=[
                        {'feature':str(name),'importance':round(float(value),6)}
                        for name,value in zip(names,values[:len(names)])
                    ]
        except Exception as exc:
            if 'different machine filter' not in str(exc):
                error=str(exc)

    if result is None and request.method=='GET':
        saved=session.get('prediction_result',{})
        if saved.get('machine_filter','')==(machine or '') and session.get('prediction_dataset_id')==active.get('id'):
            result=dict(saved)

    charts={}
    regression_rows=[]
    supervised=result and result.get('mode')=='supervised'
    unsupervised=result and result.get('mode')=='unsupervised'

    if supervised:
        y_test=result.get('y_test')
        probabilities=result.get('probabilities')
        predictions=result.get('predictions')
        if y_test is not None and probabilities is not None:
            try:
                false_positive,true_positive,_=roc_curve(y_test,probabilities)
                roc_auc=auc(false_positive,true_positive)
                fig=go.Figure()
                fig.add_trace(go.Scatter(x=false_positive,y=true_positive,mode='lines',
                                         name=f'ROC (AUC {roc_auc:.3f})',
                                         hovertemplate='False positive rate: %{x:.3f}<br>True positive rate: %{y:.3f}<extra></extra>'))
                fig.add_trace(go.Scatter(x=[0,1],y=[0,1],mode='lines',name='Chance',
                                         line={'dash':'dash','color':'#8A99A6'}))
                fig.update_xaxes(title='False Positive Rate',range=[0,1])
                fig.update_yaxes(title='True Positive Rate',range=[0,1])
                charts['roc_curve']=chart(fig,'ROC Curve')
                result['roc_auc']=round(float(roc_auc),4)
            except Exception:
                pass
        if y_test is not None and predictions is not None:
            actual=np.asarray(y_test)
            predicted=np.asarray(predictions)
            # normalize_binary_target maps the positive class to 1, which is the
            # failure class throughout the prediction workflow.
            outcome_labels=[
                'Normal correctly identified' if truth==0 and guess==0 else
                'Failure correctly caught' if truth==1 and guess==1 else
                'Failure missed' if truth==1 else
                'False alarm'
                for truth,guess in zip(actual,predicted)
            ]
            outcome_order=[
                'Normal correctly identified','Failure correctly caught',
                'Failure missed','False alarm'
            ]
            counts=pd.Series(outcome_labels).value_counts().reindex(
                outcome_order,fill_value=0
            ).rename_axis('Outcome').reset_index(name='Records')
            fig=px.bar(
                counts,x='Outcome',y='Records',text='Records',
                color='Outcome',
                color_discrete_map={
                    'Normal correctly identified':'#2E9D78',
                    'Failure correctly caught':'#2878B5',
                    'Failure missed':'#C94A4A',
                    'False alarm':'#D89A24',
                },
                labels={'Records':'Evaluation records'},
            )
            fig.update_traces(textposition='outside')
            charts['prediction_outcomes']=chart(fig,'How Well Did the Model Spot Failures?')

        explanations=result.get('explanations',[])
        if explanations:
            frame=pd.DataFrame(explanations).sort_values('importance',ascending=True).tail(12)
            fig=px.bar(frame,x='importance',y='feature',orientation='h',
                       labels={'importance':'Relative importance','feature':'Feature'},
                       color='importance',color_continuous_scale=['#DCE8F1','#2878B5'])
            charts['feature_importance']=chart(fig,'Feature Importance')

    if result and result.get('mode')=='regression':
        actual=result.get('actual',[])
        predicted=result.get('predictions',[])
        if actual and predicted:
            regression_rows=[{'actual':a,'predicted':p} for a,p in zip(actual,predicted)][:20]
            frame=pd.DataFrame({'Actual':actual,'Predicted':predicted})
            fig=px.scatter(frame,x='Actual',y='Predicted',labels={'Actual':result.get('target','Actual'),'Predicted':'Predicted'})
            low=float(min(frame['Actual'].min(),frame['Predicted'].min()))
            high=float(max(frame['Actual'].max(),frame['Predicted'].max()))
            fig.add_trace(go.Scatter(x=[low,high],y=[low,high],mode='lines',name='Ideal prediction',
                                     line={'dash':'dash','color':'#2E9D78'}))
            charts['regression_fit']=chart(fig,'Regression Holdout: Actual vs Predicted')

    if unsupervised:
        artifact=result.get('artifact',{})
        anomalies=result.get('comparison',[{}])[0].get('anomalies',0)
        anomaly_result={
            'status':'trained',
            'mode':'unsupervised',
            'anomaly_count':anomalies,
            'anomaly_rate':round(anomalies/len(df)*100,2) if len(df) else 0,
            'training_rows':result.get('training_rows',len(df)),
            'evaluation_rows':result.get('evaluation_rows',0),
            'silhouette':None
        }
        isolation=artifact.get('isolation_forest')
        kmeans=artifact.get('kmeans')
        preprocessor=artifact.get('preprocessor')
        if kmeans is not None and preprocessor is not None:
            features=artifact.get('feature_columns',[])
            X=df[features].apply(pd.to_numeric,errors='coerce') if features else pd.DataFrame()
            if not X.empty:
                try:
                    transformed=preprocessor.transform(X)
                    labels=kmeans.predict(transformed)
                    if len(set(labels))>1:
                        anomaly_result['silhouette']=round(float(silhouette_score(transformed,labels)),4)
                except Exception:
                    pass
        result['anomaly_metrics']=anomaly_result
        rows=result.get('anomaly_rows',[])
        if rows:
            frame=pd.DataFrame(rows)
            fig=px.histogram(frame,x='anomaly_score',nbins=25,
                             labels={'anomaly_score':'Anomaly score'},
                             color_discrete_sequence=['#2878B5'])
            charts['anomaly_score']=chart(fig,'Anomaly Score Distribution')
        if result.get('explanations'):
            frame=pd.DataFrame(result['explanations']).sort_values('importance',ascending=True).tail(12)
            fig=px.bar(frame,x='importance',y='feature',orientation='h',
                       labels={'importance':'Relative anomaly contribution','feature':'Sensor feature'},
                       color='importance',color_continuous_scale=['#DCE8F1','#2878B5'])
            charts['feature_importance']=chart(fig,'Top Anomaly-Contributing Features')

    best=result.get('best') if result else None
    comparison=result.get('comparison',[]) if result else []
    return render_template('model_performance.html',page='Model Performance',
                           result=result,best=best,comparison=comparison,
                           charts=charts,error=error,profile=profile,
                           binary_targets=binary_targets,regression_targets=regression_targets,
                           active_columns=target_columns,selected_target=selected_target,
                           machine_filter=machine,regression_rows=regression_rows)

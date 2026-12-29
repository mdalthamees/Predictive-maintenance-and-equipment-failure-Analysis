from flask import Blueprint,render_template,request,current_app
from pathlib import Path
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from sklearn.metrics import roc_curve,auc
from sklearn.metrics import silhouette_score
from services.active_dataset import get_active_dataset
from services.column_detection import detect_column_profile
from ml.prediction_engine import load_engine,train_supervised,train_unsupervised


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
    engine_path=Path(current_app.config['PROCESSED_FOLDER'])/active['id']/'prediction_engine.joblib' if active['id'] else None
    result=None
    error=None

    if request.method=='POST':
        target=request.form.get('target') or profile.get('failure_target')
        try:
            if target and target in df.columns:
                result=train_supervised(df,target,profile,engine_path)
            else:
                result=train_unsupervised(df,profile,engine_path)
        except Exception as exc:
            error=str(exc)
    elif engine_path and engine_path.exists():
        try:
            artifact=load_engine(engine_path)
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
                'anomaly_rows':artifact.get('anomaly_rows',[]),
                'explanations':[],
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
            error=str(exc)

    charts={}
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

    if unsupervised:
        artifact=result.get('artifact',{})
        anomalies=result.get('comparison',[{}])[0].get('anomalies',0)
        anomaly_result={
            'status':'trained',
            'mode':'unsupervised',
            'anomaly_count':anomalies,
            'anomaly_rate':round(anomalies/len(df)*100,2) if len(df) else 0,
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

    best=result.get('best') if result else None
    comparison=result.get('comparison',[]) if result else []
    return render_template('model_performance.html',page='Model Performance',
                           result=result,best=best,comparison=comparison,
                           charts=charts,error=error,profile=profile,
                           active_columns=list(df.columns))

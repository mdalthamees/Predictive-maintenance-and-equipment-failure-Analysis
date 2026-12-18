import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,confusion_matrix,classification_report
from services.feature_engineering import model_features
from services.data_loader import detect_columns

def train_compare(df, target_col=None):
    m=detect_columns(df.columns); target_col=target_col or m.get('machine_failure')
    if not target_col or target_col not in df: raise ValueError('Select a valid labelled failure target column.')
    y0=df[target_col]
    if y0.dtype=='object':
        vals=y0.astype(str).str.strip().str.lower(); mapping={'0':0,'false':0,'no':0,'normal':0,'1':1,'true':1,'yes':1,'failure':1,'failed':1}
        y=vals.map(mapping)
    else: y=pd.to_numeric(y0,errors='coerce')
    keep=y.notna(); y=y[keep].astype(int); X=model_features(df.loc[keep],target_col)
    if y.nunique()!=2 or len(y)<30: raise ValueError('Training requires at least 30 labelled rows and exactly two target classes.')
    if y.value_counts().min()<2: raise ValueError('Each class needs at least two examples for stratified validation.')
    X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=.25,random_state=42,stratify=y)
    num=X.select_dtypes(include='number').columns.tolist(); cat=X.select_dtypes(exclude='number').columns.tolist()
    prep=ColumnTransformer([('num',Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())]),num),('cat',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('encode',OneHotEncoder(handle_unknown='ignore'))]),cat)])
    candidates={'Logistic Regression':LogisticRegression(max_iter=1000,class_weight='balanced'),'Random Forest':RandomForestClassifier(n_estimators=160,min_samples_leaf=2,class_weight='balanced',random_state=42),'Gradient Boosting':HistGradientBoostingClassifier(random_state=42)}
    results=[]; fitted={}
    for name,model in candidates.items():
        pipe=Pipeline([('preprocess',prep),('model',model)])
        try:
            pipe.fit(X_train,y_train); pred=pipe.predict(X_test); prob=pipe.predict_proba(X_test)[:,1] if hasattr(pipe,'predict_proba') else None
            metrics={'model':name,'accuracy':round(accuracy_score(y_test,pred),4),'precision':round(precision_score(y_test,pred,zero_division=0),4),'recall':round(recall_score(y_test,pred,zero_division=0),4),'f1':round(f1_score(y_test,pred,zero_division=0),4),'roc_auc':round(roc_auc_score(y_test,prob),4) if prob is not None and y_test.nunique()==2 else None}
            results.append(metrics); fitted[name]=(pipe,pred,prob)
        except Exception as e: continue
    if not results: raise ValueError('No candidate model could be trained on these columns.')
    best=max(results,key=lambda x:x['f1']); pipe,pred,prob=fitted[best['model']]
    return {'comparison':results,'best':best,'confusion_matrix':confusion_matrix(y_test,pred).tolist(),'classification_report':classification_report(y_test,pred,zero_division=0),'predictions':pd.DataFrame({'actual':y_test.values,'predicted':pred,'failure_probability':prob if prob is not None else [None]*len(pred)}).to_dict('records'),'note':'Holdout stratified split; random row split assumes records are independent. Use chronological or machine-group-aware validation when repeated machine records or temporal dependence exist.'}

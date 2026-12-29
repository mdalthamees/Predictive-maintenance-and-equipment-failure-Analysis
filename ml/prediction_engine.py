from pathlib import Path
import pandas as pd
import numpy as np
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split,GroupShuffleSplit
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans
from sklearn.metrics import roc_curve,auc

from services.column_detection import detect_column_profile


POSITIVE_VALUES={'1','true','yes','fail','failure','failed','fault','defect','malfunction','down','abnormal','critical'}
NEGATIVE_VALUES={'0','false','no','normal','healthy','ok','good','pass','operational','working','up'}
OUTCOME_COLUMN_TOKENS={
    'breakdown','defect','fail','failed','failure','fault','label','malfunction',
    'outcome','response','state','status','target'
}


def normalize_binary_target(series):
    numeric=pd.to_numeric(series,errors='coerce')
    if numeric.notna().sum()==series.notna().sum():
        unique=sorted(numeric.dropna().unique().tolist())
        if len(unique)==2 and unique!=[0,1]:
            if 0 in unique:
                mapping={0:0,unique[1]:1}
            else:
                mapping={value:index for index,value in enumerate(unique)}
            numeric=numeric.map(mapping)
            unique=[0,1]
        return numeric,unique

    text=series.astype('string').str.strip().str.lower()
    labels=sorted(text.dropna().unique().tolist())
    if len(labels)==2:
        positive_labels=[label for label in labels if label in POSITIVE_VALUES]
        negative_labels=[label for label in labels if label in NEGATIVE_VALUES]
        if len(positive_labels)==1:
            positive=positive_labels[0]
            mapping={label:int(label==positive) for label in labels}
        elif len(negative_labels)==1:
            negative=negative_labels[0]
            mapping={label:int(label!=negative) for label in labels}
        else:
            mapping={label:index for index,label in enumerate(labels)}
    else:
        mapping={label:index for index,label in enumerate(labels)}

    mapped=pd.to_numeric(text.map(mapping),errors='coerce')
    return mapped, sorted(mapped.dropna().astype(int).unique().tolist())


def select_features(df, target_col=None, profile=None):
    profile=profile or detect_column_profile(df)
    excluded={target_col} if target_col else set()
    for role in ('machine_id','machine_name','timestamp','failure_target'):
        value=profile.get(role)
        if value:
            excluded.add(value)
    for column in df.columns:
        tokens=set(''.join(character.lower() if character.isalnum() else ' ' for character in str(column)).split())
        if tokens & OUTCOME_COLUMN_TOKENS:
            excluded.add(column)
    sensor_ids=set(profile.get('sensor_columns',[]))
    X=df.drop(columns=[column for column in excluded if column in df.columns],errors='ignore').copy()

    for column in X.columns:
        name=str(column).strip().lower()
        nunique=df[column].nunique(dropna=True)
        if nunique <= 1:
            X=X.drop(columns=[column])
        elif name in {'udi','product id','row_id','record_id','index'}:
            X=X.drop(columns=[column])
        elif len(df) and nunique/len(df)>0.95:
            if column not in sensor_ids:
                X=X.drop(columns=[column])
    return X


def build_preprocessor(X):
    numeric=[column for column in X.columns if pd.api.types.is_numeric_dtype(X[column])]
    categorical=[column for column in X.columns if column not in numeric]
    transformers=[]
    if numeric:
        transformers.append(('numeric',Pipeline([
            ('imputer',SimpleImputer(strategy='median')),
            ('scaler',StandardScaler())
        ]),numeric))
    if categorical:
        transformers.append(('categorical',Pipeline([
            ('imputer',SimpleImputer(strategy='most_frequent')),
            ('encoder',OneHotEncoder(handle_unknown='ignore'))
        ]),categorical))
    if not transformers:
        raise ValueError('No usable features remain after automatic feature selection.')
    return ColumnTransformer(transformers)


def chronological_split(X,y,df,target_col,profile):
    timestamp=profile.get('timestamp') if profile else None
    if timestamp and timestamp in df.columns:
        order=pd.to_datetime(df.loc[X.index,timestamp],errors='coerce')
        if order.notna().sum()>=len(order)*0.8:
            valid=order.notna()
            valid_indices=X.index[valid]
            valid_order=order[valid].sort_values()
            split_at=int(len(valid_order)*0.75)
            train_index=valid_order.index[:split_at]
            test_index=valid_order.index[split_at:]
            train_counts=pd.Series(y.loc[train_index]).value_counts()
            test_counts=pd.Series(y.loc[test_index]).value_counts()
            if len(train_counts)==2 and len(test_counts)==2:
                return X.loc[train_index],X.loc[test_index],y.loc[train_index],y.loc[test_index],'Chronological 75/25 split'
    machine_id=profile.get('machine_id') if profile else None
    if machine_id and machine_id in df.columns:
        groups=df.loc[X.index,machine_id].astype(str)
        if groups.nunique()>1:
            splitter=GroupShuffleSplit(n_splits=1,test_size=0.25,random_state=42)
            train,test=next(splitter.split(X,y,groups))
            train_index=X.index[train]; test_index=X.index[test]
            if y.loc[train_index].nunique()==2 and y.loc[test_index].nunique()==2:
                return X.loc[train_index],X.loc[test_index],y.loc[train_index],y.loc[test_index],'Machine-group-aware 75/25 split'
    train,test=train_test_split(X.index,test_size=0.25,random_state=42,stratify=y)
    return X.loc[train],X.loc[test],y.loc[train],y.loc[test],'Stratified 75/25 split'


def probability(model,pipeline,X):
    if hasattr(pipeline,'predict_proba'):
        probability_values=pipeline.predict_proba(X)
        if probability_values.shape[1]>1:
            return probability_values[:,1]
    return None


def explain_model(pipeline, X, top_n=8):
    model=pipeline.named_steps['model']
    names=None
    preprocessor=pipeline.named_steps['preprocessor']
    try:
        names=preprocessor.get_feature_names_out()
    except Exception:
        names=[str(column) for column in X.columns]
    importance=None
    if hasattr(model,'feature_importances_'):
        importance=np.asarray(model.feature_importances_)
    elif hasattr(model,'coef_'):
        importance=np.abs(np.asarray(model.coef_).reshape(-1))
    if importance is None:
        return [{'feature':'Model prediction','importance':None,'explanation':'No native feature contribution is available for this model.'}]
    pairs=[]
    for name,value in zip(names,importance[:len(names)]):
        pairs.append((str(name),float(value)))
    return [
        {'feature':name,'importance':round(value,6),
         'explanation':'Higher relative contribution to model decisions.'}
        for name,value in sorted(pairs,key=lambda item:item[1],reverse=True)[:top_n]
    ]


def risk_category(probability_value):
    if probability_value is None:
        return 'Not available'
    if probability_value>=0.85:
        return 'Critical risk'
    if probability_value>=0.65:
        return 'High risk'
    if probability_value>=0.35:
        return 'Medium risk'
    return 'Low risk'


def machine_predictions(df, pipeline, profile, feature_columns):
    machine_id=profile.get('machine_id') if profile else None
    if not machine_id or machine_id not in df.columns:
        return []
    latest=df.sort_values(by=profile.get('timestamp'),kind='stable') if profile and profile.get('timestamp') in df.columns else df
    latest=latest.drop_duplicates(subset=[machine_id],keep='last')
    X=latest.reindex(columns=feature_columns)
    if hasattr(pipeline,'predict_proba'):
        probabilities=pipeline.predict_proba(X)[:,1]
    else:
        probabilities=pipeline.predict(X).astype(float)
    rows=[]
    for index,(row,probability_value) in enumerate(zip(latest.to_dict('records'),probabilities)):
        rows.append({
            'machine_id':str(row.get(machine_id,'Unknown')),
            'prediction':int(pipeline.predict(X.iloc[[index]])[0]),
            'failure_risk':round(float(probability_value),4),
            'risk_category':risk_category(float(probability_value))
        })
    return rows[:250]


def save_engine(path, artifact):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    joblib.dump(artifact,path)


def load_engine(path):
    path=Path(path)
    if not path.exists():
        raise FileNotFoundError('No trained prediction engine is stored for this dataset.')
    return joblib.load(path)


def train_supervised(df, target_col=None, profile=None, storage_path=None):
    profile=profile or detect_column_profile(df)
    target_col=target_col or profile.get('failure_target')
    if not target_col or target_col not in df.columns:
        raise ValueError('No failure target column was selected.')

    y_raw,unique=normalize_binary_target(df[target_col])
    keep=y_raw.notna()
    y=y_raw.loc[keep].astype(int)
    X=select_features(df.loc[keep],target_col,profile)
    if len(unique)!=2 or y.nunique()!=2:
        raise ValueError('Supervised failure prediction requires exactly two target classes.')
    if len(y)<30 or y.value_counts().min()<2:
        raise ValueError('Training requires at least 30 rows and at least two examples for each target class.')

    X_train,X_test,y_train,y_test,split_method=chronological_split(X,y,df.loc[keep],target_col,profile)
    preprocessor=build_preprocessor(X)

    candidates={
        'Logistic Regression':LogisticRegression(max_iter=1000,class_weight='balanced',random_state=42),
        'Decision Tree':DecisionTreeClassifier(max_depth=8,min_samples_leaf=2,class_weight='balanced',random_state=42),
        'Random Forest':RandomForestClassifier(n_estimators=160,min_samples_leaf=2,class_weight='balanced',random_state=42,n_jobs=-1)
    }
    try:
        from xgboost import XGBClassifier
        positive_count=int(y_train.sum())
        negative_count=int(len(y_train)-positive_count)
        candidates['XGBoost']=XGBClassifier(
            n_estimators=160,max_depth=5,learning_rate=0.08,
            subsample=0.9,colsample_bytree=0.9,
            scale_pos_weight=(negative_count/positive_count if positive_count else 1),
            eval_metric='logloss',random_state=42,n_jobs=-1
        )
    except (ImportError,ModuleNotFoundError):
        pass

    results=[]
    fitted={}
    for name,model in candidates.items():
        pipeline=Pipeline([
            ('preprocessor',preprocessor),
            ('model',model)
        ])
        try:
            pipeline.fit(X_train,y_train)
            predictions=pipeline.predict(X_test)
            probabilities=probability(model,pipeline,X_test)
            metrics={
                'model':name,
                'accuracy':round(float(accuracy_score(y_test,predictions)),4),
                'precision':round(float(precision_score(y_test,predictions,zero_division=0)),4),
                'recall':round(float(recall_score(y_test,predictions,zero_division=0)),4),
                'f1':round(float(f1_score(y_test,predictions,zero_division=0)),4),
                'roc_auc':round(float(roc_auc_score(y_test,probabilities)),4) if probabilities is not None else None
            }
            results.append(metrics)
            fitted[name]=(pipeline,predictions,probabilities)
        except Exception:
            continue
    if not results:
        raise ValueError('No candidate supervised model could be trained on the selected dataset.')

    best=max(results,key=lambda item:item['f1'] if item['f1'] is not None else -1)
    pipeline,predictions,probabilities=fitted[best['model']]

    predictions_frame=pd.DataFrame({
        'actual':y_test.values,
        'predicted':predictions,
        'failure_risk':probabilities if probabilities is not None else [None]*len(predictions)
    }).to_dict('records')
    artifact={
        'mode':'supervised',
        'target':target_col,
        'profile':profile,
        'feature_columns':X.columns.tolist(),
        'pipeline':pipeline,
        'best_model':best['model'],
        'comparison':results,
        'best':best,
        'confusion_matrix':confusion_matrix(y_test,predictions).tolist(),
        'classification_report':classification_report(y_test,predictions,zero_division=0),
        'machine_predictions':machine_predictions(df.loc[keep],pipeline,profile,X.columns.tolist()),
        'split_method':split_method,
        'training_rows':len(X_train),
        'evaluation_rows':len(X_test),
        'y_test':y_test.tolist(),
        'predictions':predictions.tolist(),
        'probabilities':probabilities.tolist() if probabilities is not None else None
    }
    if storage_path:
        save_engine(storage_path,artifact)

    return {
        'status':'trained',
        'mode':'supervised',
        'target':target_col,
        'comparison':results,
        'best':best,
        'confusion_matrix':confusion_matrix(y_test,predictions).tolist(),
        'classification_report':classification_report(y_test,predictions,zero_division=0),
        'predictions':predictions_frame,
        'machine_predictions':machine_predictions(df.loc[keep],pipeline,profile,X.columns.tolist()),
        'explanations':explain_model(pipeline, X),
        'feature_columns':X.columns.tolist(),
        'split_method':split_method,
        'training_rows':len(X_train),
        'evaluation_rows':len(X_test),
        'note':'Failure risk is a calibrated-by-holdout model estimate, not a guarantee. '+split_method+'.',
        'artifact':artifact
    }


def train_unsupervised(df, profile=None, storage_path=None):
    profile=profile or detect_column_profile(df)
    numeric_columns=profile.get('sensor_columns') or profile.get('numerical_columns') or []
    numeric_columns=[column for column in numeric_columns if column in df.columns]
    if len(numeric_columns)<1:
        raise ValueError('No numerical sensor features are available for anomaly or cluster analysis.')
    X=df[numeric_columns].apply(pd.to_numeric,errors='coerce')
    X=X.replace([np.inf,-np.inf],np.nan)
    if len(X)<10:
        raise ValueError('Unsupervised analysis requires at least 10 rows.')

    preprocessor=Pipeline([
        ('imputer',SimpleImputer(strategy='median')),
        ('scaler',StandardScaler())
    ])
    transformed=preprocessor.fit_transform(X)

    isolation=IsolationForest(contamination='auto',random_state=42)
    labels=isolation.fit_predict(transformed)
    anomaly_scores=isolation.decision_function(transformed)

    k=min(3,max(1,min(3,len(X))))
    kmeans=None
    cluster_labels=None
    if k>=2:
        kmeans=KMeans(n_clusters=k,random_state=42,n_init=10)
        cluster_labels=kmeans.fit_predict(transformed)

    machine_id=profile.get('machine_id')
    anomaly_rows=[]
    for index in range(len(df)):
        anomaly_rows.append({
            'machine_id':str(df.iloc[index][machine_id]) if machine_id and machine_id in df.columns else f'Row {index+1}',
            'isolation_flag':'Anomalous pattern' if labels[index]==-1 else 'Normal pattern',
            'anomaly_score':round(float(anomaly_scores[index]),4),
            'cluster':int(cluster_labels[index]) if cluster_labels is not None else None,
            'risk_category':'Statistical anomaly' if labels[index]==-1 else 'No statistical anomaly',
            'note':'Unsupervised indication only; not a verified failure probability.'
        })

    artifact={
        'mode':'unsupervised',
        'profile':profile,
        'feature_columns':numeric_columns,
        'preprocessor':preprocessor,
        'isolation_forest':isolation,
        'kmeans':kmeans,
        'comparison':[
            {'model':'Isolation Forest','anomalies':int((labels==-1).sum()),'cluster_count':k if kmeans is not None else 0},
            {'model':'K-Means','clusters':k if kmeans is not None else 0,'sample_count':len(X)}
        ],
        'anomaly_rows':anomaly_rows[:250]
    }
    if storage_path:
        save_engine(storage_path,artifact)

    return {
        'status':'trained',
        'mode':'unsupervised',
        'target':None,
        'feature_columns':numeric_columns,
        'comparison':[
            {'model':'Isolation Forest','anomalies':int((labels==-1).sum()),'cluster_count':k if kmeans is not None else 0},
            {'model':'K-Means','clusters':k if kmeans is not None else 0,'sample_count':len(X)}
        ],
        'anomaly_rows':anomaly_rows[:250],
        'machine_predictions':[],
        'explanations':[{'feature':column,'importance':None,'explanation':'Used for multivariate statistical pattern analysis.'} for column in numeric_columns],
        'note':'No failure target was found. Isolation Forest and optional K-Means describe patterns only. Anomaly scores are not verified failure probabilities.',
        'artifact':artifact
    }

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
from sklearn.ensemble import RandomForestClassifier, IsolationForest, HistGradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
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
    for role in ('machine_id','timestamp','failure_target'):
        value=profile.get(role)
        if value:
            excluded.add(value)
    for column in df.columns:
        tokens=set(''.join(character.lower() if character.isalnum() else ' ' for character in str(column)).split())
        if tokens & OUTCOME_COLUMN_TOKENS:
            excluded.add(column)
    X=df.drop(columns=[column for column in excluded if column in df.columns],errors='ignore').copy()

    for column in X.columns:
        name=str(column).strip().lower()
        nunique=df[column].nunique(dropna=True)
        if nunique <= 1:
            X=X.drop(columns=[column])
        elif name in {'udi','product id','row_id','record_id','index'}:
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
            ('encoder',OneHotEncoder(handle_unknown='ignore',sparse_output=False))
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
    if len(y)<4 or y.value_counts().min()<2:
        raise ValueError('Training requires at least four rows and two examples from each target class.')

    test_size=max(1,int(np.ceil(len(y)*0.25)))
    can_stratify=(y.value_counts().min()>=2 and test_size>=2 and len(y)-test_size>=2)
    if can_stratify:
        train_index,test_index=train_test_split(X.index,test_size=0.25,random_state=42,stratify=y)
    elif test_size==1 and y.nunique()==2:
        held_out=y.value_counts().idxmax()
        test_index=y.index[y.eq(held_out)][:1]
        train_index=X.index.difference(test_index,sort=False)
    else:
        train_index,test_index=train_test_split(X.index,test_size=0.25,random_state=42)
    X_train,X_test=X.loc[train_index],X.loc[test_index]
    y_train,y_test=y.loc[train_index],y.loc[test_index]
    split_method='Stratified 75/25 split' if can_stratify else 'Random 75/25 fallback split'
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
        candidates['HistGradientBoosting']=HistGradientBoostingClassifier(
            max_iter=160,learning_rate=0.08,max_leaf_nodes=15,random_state=42
        )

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
                'roc_auc':round(float(roc_auc_score(y_test,probabilities)),4)
                if probabilities is not None and y_test.nunique()==2 else None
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


def available_targets(df, profile=None):
    """Return usable classification and continuous regression targets."""
    profile=profile or detect_column_profile(df)
    excluded={profile.get('machine_id'),profile.get('timestamp')}
    binary=[]
    regression=[]
    for column in df.columns:
        if column in excluded:
            continue
        values=df[column].dropna()
        counts=values.value_counts()
        name=str(column).strip().lower().replace('-','_').replace(' ','_')
        class_like=(column==profile.get('failure_target') or any(
            token in name for token in ('failure','fault','label','target','status','flag','outcome','class','defect')
        ))
        if values.nunique()==2 and len(counts) and counts.min()>=2 and (not pd.api.types.is_numeric_dtype(df[column]) or class_like):
            binary.append(column)
        elif pd.api.types.is_numeric_dtype(df[column]) and values.nunique()>1:
            regression.append(column)
    return binary,regression


def dashboard_targets(df, profile=None, limit=5):
    """Choose one detected failure target plus the highest-value sensor targets."""
    profile=profile or detect_column_profile(df)
    binary,regression=available_targets(df,profile)
    failure=profile.get('failure_target')
    if failure in binary:
        binary=[failure]+[column for column in binary if column!=failure]
    binary=binary[:1]
    priority=('temperature','vibration','pressure','speed','rpm')
    regression=sorted(
        regression,
        key=lambda column:next((i for i,token in enumerate(priority) if token in str(column).lower()),len(priority))
    )
    return binary,regression[:max(0,limit-len(binary))]


def train_regression(df, target_col, profile=None, storage_path=None):
    profile=profile or detect_column_profile(df)
    y=pd.to_numeric(df[target_col],errors='coerce').replace([np.inf,-np.inf],np.nan)
    keep=y.notna()
    y=y.loc[keep]
    X=select_features(df.loc[keep],target_col,profile)
    if len(y)<4 or y.nunique()<2:
        raise ValueError('Regression requires at least four usable rows and two target values.')
    test_size=max(1,int(np.ceil(len(y)*0.25)))
    train_index,test_index=train_test_split(X.index,test_size=test_size,random_state=42)
    X_train,X_test=X.loc[train_index],X.loc[test_index]
    y_train,y_test=y.loc[train_index],y.loc[test_index]
    preprocessor=build_preprocessor(X)
    candidates={
        'Ridge Regression':Ridge(),
        'Random Forest Regressor':RandomForestRegressor(n_estimators=160,min_samples_leaf=2,random_state=42,n_jobs=-1)
    }
    results=[]
    fitted={}
    for name,model in candidates.items():
        pipeline=Pipeline([('preprocessor',preprocessor),('model',model)])
        pipeline.fit(X_train,y_train)
        predictions=pipeline.predict(X_test)
        metrics={
            'model':name,
            'mae':round(float(mean_absolute_error(y_test,predictions)),4),
            'rmse':round(float(np.sqrt(mean_squared_error(y_test,predictions))),4),
            'r2':round(float(r2_score(y_test,predictions)),4) if len(y_test)>1 else None
        }
        results.append(metrics)
        fitted[name]=(pipeline,predictions)
    best=min(results,key=lambda item:item['rmse'])
    pipeline,predictions=fitted[best['model']]
    artifact={
        'mode':'regression','target':target_col,'profile':profile,
        'feature_columns':X.columns.tolist(),'pipeline':pipeline,
        'comparison':results,'best':best,'training_rows':len(X_train),
        'evaluation_rows':len(X_test),'predictions':predictions.tolist(),
        'actual':y_test.tolist()
    }
    if storage_path:
        save_engine(storage_path,artifact)
    return {
        'status':'trained','mode':'regression','target':target_col,
        'comparison':results,'best':best,'training_rows':len(X_train),
        'evaluation_rows':len(X_test),'predictions':predictions.tolist(),
        'actual':y_test.tolist(),'feature_columns':X.columns.tolist(),
        'artifact':artifact,'note':'Regression metrics use the held-out dataset slice.'
    }


def train_dynamic(df, target=None, profile=None, storage_path=None, machine_filter=''):
    """Shared target-aware trainer for prediction and model-performance pages."""
    profile=profile or detect_column_profile(df)
    target=(target or '').strip()
    if not target:
        result=train_unsupervised(df,profile,storage_path)
        result['fallback_reason']='Automatic / anomaly mode selected. Sensor anomaly scoring was trained on the active dataset slice.'
    else:
        binary,regression=available_targets(df,profile)
        if target in binary:
            try:
                result=train_supervised(df,target,profile,storage_path)
            except ValueError as exc:
                result=train_unsupervised(df,profile,storage_path)
                result['fallback_reason']=f"Supervised training could not use '{target}' in this machine slice ({exc}). Anomaly mode was used."
        elif target in regression:
            result=train_regression(df,target,profile,storage_path)
        else:
            result=train_unsupervised(df,profile,storage_path)
            result['fallback_reason']=f"'{target}' has fewer than two usable classes with two records per class in the active machine slice. Anomaly mode was used."
    artifact=result.get('artifact')
    if artifact is not None:
        artifact['machine_filter']=machine_filter or ''
        if result.get('mode') in {'supervised','regression'}:
            try:
                result['anomaly_rows']=train_unsupervised(df,profile).get('anomaly_rows',[])
                artifact['anomaly_rows']=result['anomaly_rows']
            except ValueError:
                result['anomaly_rows']=[]
        if storage_path:
            save_engine(storage_path,artifact)
    return result


def train_unsupervised(df, profile=None, storage_path=None):
    profile=profile or detect_column_profile(df)
    numeric_columns=profile.get('sensor_columns') or profile.get('numerical_columns') or []
    numeric_columns=[column for column in numeric_columns if column in df.columns]
    if len(numeric_columns)<1:
        raise ValueError('No numerical sensor features are available for anomaly or cluster analysis.')
    X=df[numeric_columns].apply(pd.to_numeric,errors='coerce')
    X=X.replace([np.inf,-np.inf],np.nan)
    if len(X)<2:
        raise ValueError('Anomaly detection requires at least two usable rows in the selected machine slice.')

    train_index,test_index=train_test_split(X.index,test_size=0.25,random_state=42)

    preprocessor=Pipeline([
        ('imputer',SimpleImputer(strategy='median')),
        ('scaler',StandardScaler())
    ])
    train_values=preprocessor.fit_transform(X.loc[train_index])
    test_values=preprocessor.transform(X.loc[test_index])

    isolation=IsolationForest(contamination='auto',random_state=42)
    train_labels=isolation.fit_predict(train_values)
    test_labels=isolation.predict(test_values)
    train_scores=isolation.decision_function(train_values)
    test_scores=isolation.decision_function(test_values)
    positions=pd.Index(train_index.tolist()+test_index.tolist())
    labels=np.r_[train_labels,test_labels]
    anomaly_scores=np.r_[train_scores,test_scores]
    transformed=np.vstack([train_values,test_values])

    k=min(3,len(train_index))
    kmeans=None
    cluster_labels=None
    if k>=2:
        kmeans=KMeans(n_clusters=k,random_state=42,n_init=10)
        kmeans.fit(train_values)
        cluster_labels=np.r_[kmeans.predict(train_values),kmeans.predict(test_values)]

    machine_id=profile.get('machine_id')
    anomaly_rows=[]
    ordered_df=df.loc[positions]
    for index in range(len(ordered_df)):
        anomaly_rows.append({
            'machine_id':str(ordered_df.iloc[index][machine_id]) if machine_id and machine_id in df.columns else f'Row {index+1}',
            'isolation_flag':'Anomalous pattern' if labels[index]==-1 else 'Normal pattern',
            'anomaly_score':round(float(anomaly_scores[index]),4),
            'cluster':int(cluster_labels[index]) if cluster_labels is not None else None,
            'risk_category':'Statistical anomaly' if labels[index]==-1 else 'No statistical anomaly',
            'note':'Unsupervised indication only; not a verified failure probability.'
        })

    anomaly_mask=labels==-1
    normal_mask=~anomaly_mask
    deviation=np.abs(transformed)
    contributions=(np.maximum(deviation[anomaly_mask].mean(axis=0)-deviation[normal_mask].mean(axis=0),0)
                   if anomaly_mask.any() and normal_mask.any() else deviation.mean(axis=0))
    explanations=sorted(
        [{'feature':str(column),'importance':round(float(value),6),
          'explanation':'Relative sensor deviation among anomalous records.'}
         for column,value in zip(numeric_columns,contributions)],
        key=lambda item:item['importance'],reverse=True
    )[:8]
    anomaly_count=int(anomaly_mask.sum())
    artifact={
        'mode':'unsupervised',
        'profile':profile,
        'feature_columns':numeric_columns,
        'preprocessor':preprocessor,
        'isolation_forest':isolation,
        'kmeans':kmeans,
        'comparison':[
            {'model':'Isolation Forest','anomalies':anomaly_count,'cluster_count':k if kmeans is not None else 0},
            {'model':'K-Means','clusters':k if kmeans is not None else 0,'sample_count':len(X)}
        ],
        'anomaly_rows':anomaly_rows[:250],
        'training_rows':len(train_index),
        'evaluation_rows':len(test_index),
        'explanations':explanations
    }
    if storage_path:
        save_engine(storage_path,artifact)

    return {
        'status':'trained',
        'mode':'unsupervised',
        'target':None,
        'feature_columns':numeric_columns,
        'comparison':[
            {'model':'Isolation Forest','anomalies':anomaly_count,'cluster_count':k if kmeans is not None else 0},
            {'model':'K-Means','clusters':k if kmeans is not None else 0,'sample_count':len(X)}
        ],
        'anomaly_rows':anomaly_rows[:250],
        'training_rows':len(train_index),
        'evaluation_rows':len(test_index),
        'machine_predictions':[],
        'explanations':explanations,
        'note':'No failure target was found. Isolation Forest and optional K-Means describe patterns only. Anomaly scores are not verified failure probabilities.',
        'artifact':artifact
    }

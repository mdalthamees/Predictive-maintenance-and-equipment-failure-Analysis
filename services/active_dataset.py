from pathlib import Path
import pandas as pd
import json
from flask import session, current_app
from .data_loader import read_sample
from .column_detection import detect_column_profile


def get_active_profile(df, active):
    profile=active.get('profile')
    if profile:
        return profile
    profile=detect_column_profile(df)
    return profile


def get_active_dataset():
    dataset_id=session.get('active_dataset_id')
    if dataset_id:
        dataset_folder=Path(current_app.config['PROCESSED_FOLDER'])/dataset_id
        source=dataset_folder/'source.csv'
        processed=source if source.exists() else dataset_folder/'cleaned.csv'
        if processed.exists():
            profile_file=processed.parent/'column_profile.json'
            profile=None
            if profile_file.exists():
                profile=json.loads(profile_file.read_text(encoding='utf-8'))
            return pd.read_csv(processed), {
                'id':dataset_id,
                'filename':session.get('active_dataset_name','Uploaded dataset'),
                'uploaded':True,
                'profile':profile
            }
    return read_sample(current_app.config['SAMPLE_DATA']), {
        'id':None,
        'filename':'Synthetic demo dataset',
        'uploaded':False,
        'profile':None
    }


def set_active_dataset(dataset_id, filename):
    session['active_dataset_id']=dataset_id
    session['active_dataset_name']=filename
    session.pop('prediction_result',None)
    session.pop('prediction_dataset_id',None)
    session.pop('prediction_target',None)
    session.pop('prediction_mode',None)

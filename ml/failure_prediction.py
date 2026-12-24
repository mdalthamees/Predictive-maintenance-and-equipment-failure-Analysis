from .prediction_engine import train_supervised,train_unsupervised
from services.column_detection import detect_column_profile


def train_compare(df, target_col=None, profile=None, storage_path=None):
    profile=profile or detect_column_profile(df)
    target_col=target_col or profile.get('failure_target')
    if target_col and target_col in df.columns:
        return train_supervised(df,target_col,profile,storage_path)
    return train_unsupervised(df,profile,storage_path)

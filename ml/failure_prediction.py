from .prediction_engine import train_dynamic


def train_compare(df, target_col=None, profile=None, storage_path=None):
    return train_dynamic(df,target_col,profile,storage_path)

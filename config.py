import os
from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent
class Config:
    SECRET_KEY = os.environ.get('SECRET_KEY', 'local-demo-change-this-key')
    MAX_CONTENT_LENGTH = 12 * 1024 * 1024
    UPLOAD_FOLDER = str(BASE_DIR / 'data' / 'uploads')
    PROCESSED_FOLDER = str(BASE_DIR / 'data' / 'processed')
    ACTIVE_DATASET_FOLDER = str(BASE_DIR / 'data' / 'processed')
    SAMPLE_DATA = str(BASE_DIR / 'data' / 'sample' / 'synthetic_manufacturing.csv')
    ALLOWED_EXTENSIONS = {'csv', 'xlsx', 'xlsm'}

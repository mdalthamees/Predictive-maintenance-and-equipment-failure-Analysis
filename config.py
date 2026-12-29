import os
from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent
if os.environ.get('VERCEL'):
    DATA_ROOT = '/tmp/predictive-maintenance'
else:
    DATA_ROOT = str(BASE_DIR / 'data')
class Config:
    SECRET_KEY = os.environ.get('SECRET_KEY', 'local-demo-change-this-key')
    MAX_CONTENT_LENGTH = 12 * 1024 * 1024
    UPLOAD_FOLDER = str(Path(DATA_ROOT) / 'uploads')
    PROCESSED_FOLDER = str(Path(DATA_ROOT) / 'processed')
    ACTIVE_DATASET_FOLDER = str(Path(DATA_ROOT) / 'processed')
    SAMPLE_DATA = str(BASE_DIR / 'data' / 'sample' / 'synthetic_manufacturing.csv')
    ALLOWED_EXTENSIONS = {'csv', 'xlsx', 'xlsm'}

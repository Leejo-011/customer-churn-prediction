import os
from datetime import datetime
import logging
from pathlib import Path

#create_dir
parent = Path(__file__).resolve().parents[1]
log_dir = parent/"logs"
log_dir.mkdir(exist_ok=True, parents=True)

#log name
log_name = f"{datetime.now().strftime('%Y-%m-%d-%H-%M-%S')}.log"
log_path = os.path.join(log_dir,log_name)

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

file_handler = logging.FileHandler(log_path, encoding="utf-8")
file_handler.setLevel(logging.INFO)

formatter = logging.Formatter("[%(asctime)s] %(lineno)d %(name)s - %(levelname)s - %(message)s")

file_handler.setFormatter(formatter)

if not logger.handlers:
    logger.addHandler(file_handler)
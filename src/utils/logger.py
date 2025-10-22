import os
import logging
from pathlib import Path
from datetime import datetime

# Import with fallback
try:
    from config import LOG_DIR, LOG_LEVEL, LOG_FORMAT, LOG_DATE_FORMAT
except ImportError:
    # Fallback configuration if config.py is not available
    BASE_DIR = Path(__file__).parent.parent.parent
    LOG_DIR = BASE_DIR / "data" / "logs"
    LOG_LEVEL = 'INFO'
    LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    LOG_DATE_FORMAT = '%Y-%m-%d %H:%M:%S'

# Ensure log directory exists
os.makedirs(LOG_DIR, exist_ok=True)

def get_logger(name: str, log_file: str = None) -> logging.Logger:
    """
    Create and configure a logger with both file and console handlers
    
    Args:
        name: Logger name (typically module name)
        log_file: Optional specific log file name. If None, uses name.log
    
    Returns:
        Configured logger instance
    """
    logger = logging.getLogger(name)
    
    # Only configure if not already configured
    if not logger.handlers:
        # Set log level from config
        level = getattr(logging, LOG_LEVEL.upper(), logging.INFO)
        logger.setLevel(level)
        
        # Create formatter
        formatter = logging.Formatter(LOG_FORMAT, datefmt=LOG_DATE_FORMAT)
        
        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(level)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
        
        # File handler
        if log_file is None:
            log_file = f"{name}.log"
        
        file_path = os.path.join(LOG_DIR, log_file)
        file_handler = logging.FileHandler(file_path, encoding='utf-8')
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        
        # Prevent propagation to root logger
        logger.propagate = False
    
    return logger

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# Base directories
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
OUTPUTS_DIR = DATA_DIR / "outputs"
LOGS_DIR = DATA_DIR / "logs"
LOG_DIR = LOGS_DIR  # Alias for compatibility
RAW_HTML_DIR = RAW_DIR  # Alias for HTML storage

# Create directories if they don't exist
for directory in [DATA_DIR, RAW_DIR, PROCESSED_DIR, OUTPUTS_DIR, LOGS_DIR]:
    os.makedirs(directory, exist_ok=True)

# User agents for web scraping
USER_AGENTS = [
    'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
    'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/119.0.0.0 Safari/537.36',
    'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
    'Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:121.0) Gecko/20100101 Firefox/121.0',
    'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.1 Safari/605.1.15'
]

# Scraper delays (in seconds)
SCRAPER_DELAY_MIN = 2
SCRAPER_DELAY_MAX = 5

# Scraper timeouts
SCRAPER_TIMEOUT = 30
SCRAPER_MAX_RETRIES = 3

# Scraper configuration
SCRAPER_CONFIG = {
    'user_agent': USER_AGENTS[0],
    'delay_min': SCRAPER_DELAY_MIN,
    'delay_max': SCRAPER_DELAY_MAX,
    'timeout': SCRAPER_TIMEOUT,
    'max_retries': SCRAPER_MAX_RETRIES,
    'headless': True
}

# Database URLs
ACM_BASE_URL = 'https://dl.acm.org'
SAGE_BASE_URL = 'https://journals.sagepub.com'
SCIENCEDIRECT_BASE_URL = 'https://www.sciencedirect.com'

# API keys
OPENAI_API_KEY = os.getenv('OPENAI_API_KEY', '')
SEMANTIC_SCHOLAR_API_KEY = os.getenv('SEMANTIC_SCHOLAR_API_KEY', '')

# Analysis configuration
SIMILARITY_THRESHOLD = 0.95
MIN_TERM_FREQUENCY = 3
CLUSTERING_METHODS = ['single', 'complete', 'average']

# Logging configuration
LOG_LEVEL = os.getenv('LOG_LEVEL', 'INFO')
LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
LOG_DATE_FORMAT = '%Y-%m-%d %H:%M:%S'

# Selenium configuration
SELENIUM_HEADLESS = os.getenv('SELENIUM_HEADLESS', 'True').lower() == 'true'
SELENIUM_WINDOW_SIZE = '1920,1080'

# ArXiv API configuration
ARXIV_BASE_URL = 'http://export.arxiv.org/api/query'
ARXIV_MAX_RESULTS = 100

# Semantic Scholar API configuration
SEMANTIC_SCHOLAR_BASE_URL = 'https://api.semanticscholar.org/graph/v1'
SEMANTIC_SCHOLAR_MAX_RESULTS = 100

# CrossRef API configuration
CROSSREF_BASE_URL = 'https://api.crossref.org/works'
CROSSREF_MAX_RESULTS = 100

# Export configuration
EXPORT_FORMATS = ['json', 'csv', 'bibtex', 'ris']
DEFAULT_EXPORT_FORMAT = 'json'

# Predefined terms for RF3 analysis
PREDEFINED_TERMS = [
    "Generative models", "Prompting", "Machine learning", "Multimodality", 
    "Fine-tuning", "Training data", "Algorithmic bias", "Explainability", 
    "Transparency", "Ethics", "Privacy", "Personalization", 
    "Human-AI interaction", "AI literacy", "Co-creation"
]

# Similarity threshold for duplicate detection
DUPLICATE_THRESHOLD = 0.95

# Enhanced database configurations with multiple search strategies
DATABASE_CONFIGS = {
    "acm": {
        "name": "ACM Digital Library",
        "base_url": "https://dl.acm.org/",
        "search_urls": [
            "https://dl.acm.org/action/doSearch?fillQuickSearch=false&target=advanced&AllField=",
            "https://dl.acm.org/action/doSearch?AllField=",
            "https://dl.acm.org/search/advanced?AllField="
        ],
        "selectors": [
            'h5.issue-item__title a[href*="/doi/"]',
            '.issue-item__title a[href*="/doi/"]', 
            '.hlFld-Title a[href*="/doi/"]',
            'a[href*="/doi/10.1145/"]',
            '.search__item .issue-item__title a',
            'h3 a[href*="/doi/"]',
            '.search-result-item a[href*="/doi/"]',
            '.search-result__xsl-body a[href*="/doi/"]'
        ],
        "login_required": False
    },
    "sage": {
        "name": "SAGE Journals",
        "base_url": "https://journals.sagepub.com/",
        "search_urls": [
            "https://journals.sagepub.com/action/doSearch?AllField=",
            "https://journals.sagepub.com/search/advanced?AllField=",
            "https://journals.sagepub.com/search?q="
        ],
        "selectors": [
            'h5.issue-item__title a[href*="/doi/"]',
            '.issue-item__title a[href*="/doi/"]',
            '.hlFld-Title a[href*="/doi/"]',
            'a[href*="/doi/10.1177/"]',
            '.search-result-item a[href*="/doi/"]',
            '.art_title a[href*="/doi/"]',
            'h3 a[href*="/doi/"]'
        ],
        "login_required": False
    },
    "sciencedirect": {
        "name": "ScienceDirect",
        "base_url": "https://www.sciencedirect.com/",
        "search_urls": [
            "https://www.sciencedirect.com/search?qs=",
            "https://www.sciencedirect.com/search/advanced?qs=",
            "https://www.sciencedirect.com/search?query="
        ],
        "selectors": [
            'a[href*="/science/article/"]',
            '.result-list-item-title a[href*="/article/"]',
            'h2 a[href*="/science/article/"]',
            '.searchresult a[href*="/article/"]'
        ],
        "login_required": False
    }
}

# Backup APIs for when scraping fails (ethical alternatives)
BACKUP_DATA_SOURCES = {
    "arxiv": "https://export.arxiv.org/api/query",
    "crossref": "https://api.crossref.org/works",
    "semantic_scholar": "https://api.semanticscholar.org/graph/v1/paper/search"
}

# Rate limiting and retry configuration
RETRY_DELAYS = [3, 6, 12]  # Exponential backoff
MAX_SCRAPE_ATTEMPTS = 3
CAPTCHA_DETECTION_PHRASES = [
    'captcha', 'recaptcha', 'robot', 'automated', 'suspicious activity',
    'rate limit', 'too many requests', 'access denied', 'forbidden'
]

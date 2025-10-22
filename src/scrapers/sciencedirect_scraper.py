import time
import random
import re
from urllib.parse import quote
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from bs4 import BeautifulSoup
from typing import List, Dict, Optional
from src.scrapers.enhanced_scraper import EnhancedScraper
from src.utils.logger import get_logger
from config import USER_AGENTS, SCRAPER_DELAY_MIN, SCRAPER_DELAY_MAX

class ScienceDirectScraper(EnhancedScraper):
    """
    Real ScienceDirect scraper using enhanced architecture.
    Inherits all advanced features: multiple selectors, fallback APIs, etc.
    """
    
    def __init__(self):
        super().__init__('sciencedirect')
        self.logger.info("✓ ScienceDirect Scraper initialized with enhanced capabilities")
        self.base_url = "https://www.sciencedirect.com"
        self.driver = None
        self._setup_driver()

    def _setup_driver(self):
        chrome_options = Options()
        chrome_options.add_argument(f"--user-agent={random.choice(USER_AGENTS)}")
        chrome_options.add_argument("--headless=new")
        self.driver = webdriver.Chrome(options=chrome_options)

    def login(self, username: Optional[str] = None, password: Optional[str] = None) -> bool:
        self.logger.info("ScienceDirect anonymous access")
        return True

    def search(self, query: str, max_results: int) -> List[str]:
        self.logger.info(f"Searching ScienceDirect for: '{query}'")
        
        encoded_query = quote(query)
        search_url = f"{self.base_url}/search?qs={encoded_query}"
        
        article_urls = []
        
        try:
            self.driver.get(search_url)
            time.sleep(random.uniform(SCRAPER_DELAY_MIN, SCRAPER_DELAY_MAX))
            
            soup = BeautifulSoup(self.driver.page_source, 'html.parser')
            links = soup.select('a[href*="/science/article/"]')
            
            for link in links[:max_results]:
                href = link.get('href')
                if href and '/science/article/' in href:
                    if not href.startswith('http'):
                        href = self.base_url + href
                    article_urls.append(href)
                    
        except Exception as e:
            self.logger.error(f"ScienceDirect search failed: {e}")
        
        return article_urls

    def download_article(self, article_url: str) -> Optional[Dict]:
        try:
            self.driver.get(article_url)
            time.sleep(random.uniform(SCRAPER_DELAY_MIN, SCRAPER_DELAY_MAX))
            return self.extract_metadata(self.driver.page_source, article_url)
        except Exception as e:
            self.logger.error(f"ScienceDirect download failed: {e}")
            return None

    def extract_metadata(self, html_content: str, article_url: str) -> Optional[Dict]:
        soup = BeautifulSoup(html_content, 'html.parser')
        
        try:
            title_elem = soup.find('h1', class_='title-text')
            title = title_elem.get_text(strip=True) if title_elem else "Unknown"
            
            authors = []
            author_elems = soup.select('.author .given-name, .author .surname')
            authors = [elem.get_text(strip=True) for elem in author_elems]
            
            abstract = ""
            abstract_elem = soup.find('div', id='abstracts')
            if abstract_elem:
                abstract = abstract_elem.get_text(strip=True)
            
            return {
                'doi': '',
                'title': title,
                'authors': authors,
                'abstract': abstract,
                'keywords': [],
                'year': 2024,
                'journal': 'ScienceDirect',
                'country': 'Unknown',
                'source': 'ScienceDirect',
                'url': article_url,
                'scraped_at': time.time()
            }
            
        except Exception as e:
            self.logger.error(f"ScienceDirect metadata extraction failed: {e}")
            return None

    def cleanup(self):
        if self.driver:
            self.driver.quit()

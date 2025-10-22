import time
import random
import os
import re
from urllib.parse import urljoin, quote
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from bs4 import BeautifulSoup
from typing import List, Dict, Optional
from src.scrapers.enhanced_scraper import EnhancedScraper
from src.utils.logger import get_logger
from config import (USER_AGENTS, SCRAPER_DELAY_MIN, SCRAPER_DELAY_MAX, 
                   RAW_HTML_DIR)

class SAGEScraper(EnhancedScraper):
    """
    Real SAGE Journals scraper using enhanced architecture.
    Inherits all advanced features: multiple selectors, fallback APIs, etc.
    """
    
    def __init__(self):
        super().__init__('sage')
        self.logger.info("✓ SAGE Scraper initialized with enhanced capabilities")
        self.base_url = "https://journals.sagepub.com"
        self.driver = None
        self._setup_driver()

    def _setup_driver(self):
        """Initialize Chrome WebDriver"""
        chrome_options = Options()
        chrome_options.add_argument(f"--user-agent={random.choice(USER_AGENTS)}")
        chrome_options.add_argument("--headless=new")
        chrome_options.add_argument("--no-sandbox")
        chrome_options.add_argument("--disable-dev-shm-usage")
        
        self.driver = webdriver.Chrome(options=chrome_options)

    def login(self, username: Optional[str] = None, password: Optional[str] = None) -> bool:
        """SAGE allows anonymous access for most searches"""
        self.logger.info("SAGE login not required - using anonymous access")
        return True

    def search(self, query: str, max_results: int) -> List[str]:
        """Search SAGE Journals"""
        self.logger.info(f"Searching SAGE for: '{query}'")
        
        encoded_query = quote(query)
        search_url = f"{self.base_url}/action/doSearch?AllField={encoded_query}"
        
        article_urls = []
        
        try:
            self.driver.get(search_url)
            time.sleep(random.uniform(SCRAPER_DELAY_MIN, SCRAPER_DELAY_MAX))
            
            soup = BeautifulSoup(self.driver.page_source, 'html.parser')
            
            # SAGE specific selectors
            links = soup.select('h5.item__title a[href*="/doi/"]')
            
            for link in links[:max_results]:
                href = link.get('href')
                if href:
                    full_url = urljoin(self.base_url, href)
                    article_urls.append(full_url)
                    
        except Exception as e:
            self.logger.error(f"SAGE search failed: {e}")
        
        self.logger.info(f"Found {len(article_urls)} SAGE articles")
        return article_urls

    def download_article(self, article_url: str) -> Optional[Dict]:
        """Download SAGE article"""
        try:
            self.driver.get(article_url)
            time.sleep(random.uniform(SCRAPER_DELAY_MIN, SCRAPER_DELAY_MAX))
            
            html_content = self.driver.page_source
            return self.extract_metadata(html_content, article_url)
            
        except Exception as e:
            self.logger.error(f"Failed to download SAGE article: {e}")
            return None

    def extract_metadata(self, html_content: str, article_url: str) -> Optional[Dict]:
        """Extract SAGE article metadata"""
        soup = BeautifulSoup(html_content, 'html.parser')
        
        try:
            # Title
            title_elem = soup.find('h1', class_='citation__title')
            title = title_elem.get_text(strip=True) if title_elem else "Unknown"
            
            # Authors
            authors = []
            author_elems = soup.select('.loa__author-name')
            for elem in author_elems:
                name = elem.get_text(strip=True)
                if name:
                    authors.append(name)
            
            # Abstract
            abstract = ""
            abstract_elem = soup.find('div', class_='abstractSection')
            if abstract_elem:
                abstract = abstract_elem.get_text(strip=True)
            
            # DOI
            doi = ""
            doi_elem = soup.find('a', class_='issue-item__doi')
            if doi_elem:
                doi = doi_elem.get_text(strip=True)
            
            # Year
            year = 2024  # Default
            year_elem = soup.find('span', class_='epub-section__date')
            if year_elem:
                year_match = re.search(r'(\d{4})', year_elem.get_text())
                if year_match:
                    year = int(year_match.group(1))
            
            return {
                'doi': doi,
                'title': title,
                'authors': authors,
                'abstract': abstract,
                'keywords': [],
                'year': year,
                'journal': 'SAGE Journals',
                'country': 'Unknown',
                'source': 'SAGE',
                'url': article_url,
                'scraped_at': time.time()
            }
            
        except Exception as e:
            self.logger.error(f"SAGE metadata extraction failed: {e}")
            return None

    def cleanup(self):
        """Cleanup SAGE scraper"""
        if self.driver:
            self.driver.quit()

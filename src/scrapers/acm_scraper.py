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
from selenium.common.exceptions import TimeoutException, NoSuchElementException
from bs4 import BeautifulSoup
from typing import List, Dict, Optional
from src.scrapers.enhanced_scraper import EnhancedScraper
from src.utils.logger import get_logger
from config import (USER_AGENTS, SCRAPER_DELAY_MIN, SCRAPER_DELAY_MAX, 
                   REQUEST_TIMEOUT, RAW_HTML_DIR, ACM_USERNAME, ACM_PASSWORD)

class ACMScraper(EnhancedScraper):
    """
    Real ACM Digital Library scraper using enhanced architecture.
    Inherits all advanced features: multiple selectors, fallback APIs, etc.
    """
    
    def __init__(self):
        super().__init__('acm')
        self.logger.info("✓ ACM Scraper initialized with enhanced capabilities")

    def login(self, username: Optional[str] = None, password: Optional[str] = None) -> bool:
        """
        Login to ACM Digital Library using institutional credentials.
        
        ACM now requires institutional access for full-text, but search should work anonymously.
        """
        try:
            # Try institutional login if credentials provided
            username = username or ACM_USERNAME
            password = password or ACM_PASSWORD
            
            if username and password:
                self.logger.info("Attempting ACM institutional login...")
                
                # Navigate to ACM login page
                login_url = "https://dl.acm.org/action/showLogin"
                self.driver.get(login_url)
                time.sleep(3)
                
                # Look for institutional login options
                institutional_login = self.driver.find_elements(By.PARTIAL_LINK_TEXT, "Institution")
                if institutional_login:
                    institutional_login[0].click()
                    time.sleep(3)
                    
                    # Try to find and fill login form
                    username_field = self.driver.find_elements(By.NAME, "username") or \
                                   self.driver.find_elements(By.ID, "username") or \
                                   self.driver.find_elements(By.CSS_SELECTOR, "input[type='text']")
                    
                    password_field = self.driver.find_elements(By.NAME, "password") or \
                                   self.driver.find_elements(By.ID, "password") or \
                                   self.driver.find_elements(By.CSS_SELECTOR, "input[type='password']")
                    
                    if username_field and password_field:
                        username_field[0].send_keys(username)
                        password_field[0].send_keys(password)
                        
                        # Submit form
                        submit_btn = self.driver.find_elements(By.CSS_SELECTOR, "input[type='submit'], button[type='submit']")
                        if submit_btn:
                            submit_btn[0].click()
                            time.sleep(5)
                            
                            # Check if login successful
                            if "logout" in self.driver.page_source.lower() or "sign out" in self.driver.page_source.lower():
                                self.logger.info("✓ ACM institutional login successful")
                                self.logged_in = True
                                return True
                
                self.logger.warning("Institutional login failed, continuing with anonymous access")
            
            self.logger.info("Using ACM anonymous access")
            return True
            
        except Exception as e:
            self.logger.error(f"Login attempt failed: {e}")
            self.logger.info("Falling back to anonymous access")
            return True

    def search(self, query: str, max_results: int) -> List[str]:
        """
        Search ACM Digital Library for articles matching query.
        
        Args:
            query: Search terms
            max_results: Maximum articles to find
            
        Returns:
            List of article URLs
        """
        self.logger.info(f"Searching ACM for: '{query}' (max {max_results} results)")
        
        # Updated ACM search URL format
        encoded_query = quote(query)
        search_url = f"{self.base_url}/action/doSearch?fillQuickSearch=false&target=advanced&AllField={encoded_query}"
        
        article_urls = []
        page = 1
        
        try:
            self.logger.info(f"Navigating to: {search_url}")
            self.driver.get(search_url)
            time.sleep(random.uniform(SCRAPER_DELAY_MIN, SCRAPER_DELAY_MAX))
            
            # Save page HTML for debugging
            page_html = self.driver.page_source
            debug_file = os.path.join(RAW_HTML_DIR, f"acm_search_debug_{int(time.time())}.html")
            with open(debug_file, 'w', encoding='utf-8') as f:
                f.write(page_html)
            self.logger.info(f"Debug: Saved page HTML to {debug_file}")
            
            while len(article_urls) < max_results:
                self.logger.info(f"Scraping page {page}...")
                
                # Parse current page
                soup = BeautifulSoup(self.driver.page_source, 'html.parser')
                
                # Updated selectors for ACM Digital Library
                article_selectors = [
                    'h5.issue-item__title a[href*="/doi/"]',  # Original selector
                    '.issue-item__title a[href*="/doi/"]',    # Alternative 1
                    '.hlFld-Title a[href*="/doi/"]',          # Alternative 2
                    'a[href*="/doi/10.1145/"]',               # Alternative 3 (ACM DOI pattern)
                    '.search__item .issue-item__title a',     # Alternative 4
                    'h3 a[href*="/doi/"]',                    # Alternative 5
                ]
                
                article_links = []
                for selector in article_selectors:
                    links = soup.select(selector)
                    if links:
                        self.logger.info(f"Found {len(links)} articles with selector: {selector}")
                        article_links = links
                        break
                
                # Debug: Log what we found
                all_links = soup.find_all('a', href=True)
                doi_links = [link for link in all_links if '/doi/' in link.get('href', '')]
                self.logger.info(f"Debug: Found {len(all_links)} total links, {len(doi_links)} DOI links")
                
                if not article_links:
                    # Try to find any search results
                    search_results = soup.select('.issue-item, .search-result, .search__item')
                    self.logger.info(f"Debug: Found {len(search_results)} search result containers")
                    
                    # Check if we hit a CAPTCHA or access restriction
                    if 'captcha' in self.driver.page_source.lower():
                        self.logger.error("CAPTCHA detected - stopping scrape")
                        break
                    
                    if 'access denied' in self.driver.page_source.lower() or 'forbidden' in self.driver.page_source.lower():
                        self.logger.error("Access denied - may need institutional login")
                        break
                    
                    self.logger.warning("No articles found with any selector - page structure may have changed")
                    break
                
                for link in article_links:
                    href = link.get('href')
                    if href:
                        if href.startswith('/'):
                            full_url = urljoin(self.base_url, href)
                        else:
                            full_url = href
                        article_urls.append(full_url)
                        self.logger.info(f"Found article: {full_url}")
                        
                        if len(article_urls) >= max_results:
                            break
                
                # Try to go to next page only if we found results
                if article_links:
                    try:
                        next_selectors = [
                            "a.pagination__btn--next:not(.disabled)",
                            ".pagination-next-link",
                            "a[aria-label='Next']"
                        ]
                        
                        next_button = None
                        for selector in next_selectors:
                            next_button = self.driver.find_elements(By.CSS_SELECTOR, selector)
                            if next_button:
                                break
                        
                        if next_button and next_button[0].is_enabled():
                            next_button[0].click()
                            page += 1
                            time.sleep(random.uniform(SCRAPER_DELAY_MIN, SCRAPER_DELAY_MAX))
                        else:
                            self.logger.info("No next page available")
                            break
                    except Exception as e:
                        self.logger.info(f"Pagination ended: {e}")
                        break
                else:
                    break
                    
        except Exception as e:
            self.logger.error(f"Search failed: {e}")
            # Save error state for debugging
            try:
                error_html = self.driver.page_source
                error_file = os.path.join(RAW_HTML_DIR, f"acm_error_{int(time.time())}.html")
                with open(error_file, 'w', encoding='utf-8') as f:
                    f.write(error_html)
                self.logger.info(f"Error HTML saved to: {error_file}")
            except:
                pass
        
        self.logger.info(f"Found {len(article_urls)} article URLs")
        return article_urls[:max_results]

    def download_article(self, article_url: str) -> Optional[Dict]:
        """
        Download and extract metadata from single ACM article.
        """
        self.logger.info(f"Downloading: {article_url}")
        
        try:
            self.driver.get(article_url)
            time.sleep(random.uniform(SCRAPER_DELAY_MIN, SCRAPER_DELAY_MAX))
            
            # Save raw HTML for debugging
            html_content = self.driver.page_source
            self._save_raw_html(article_url, html_content)
            
            # Extract metadata
            return self.extract_metadata(html_content, article_url)
            
        except Exception as e:
            self.logger.error(f"Failed to download {article_url}: {e}")
            return None

    def extract_metadata(self, html_content: str, article_url: str) -> Optional[Dict]:
        """
        Extract structured metadata from ACM article HTML.
        
        Extracts: DOI, title, authors, abstract, keywords, year, journal, country
        """
        soup = BeautifulSoup(html_content, 'html.parser')
        
        try:
            # Title
            title_elem = soup.find('h1', class_='citation__title')
            title = title_elem.get_text(strip=True) if title_elem else "Unknown Title"
            
            # DOI
            doi_elem = soup.find('a', class_='issue-item__doi')
            doi = doi_elem.get_text(strip=True) if doi_elem else ""
            
            # Authors
            author_elems = soup.select('span.loa__author-name span[property="name"]')
            authors = [elem.get_text(strip=True) for elem in author_elems]
            
            # Abstract
            abstract_elem = soup.find('div', class_='abstractSection')
            abstract = ""
            if abstract_elem:
                # Remove section title
                abstract_text = abstract_elem.get_text(strip=True)
                abstract = re.sub(r'^Abstract\s*', '', abstract_text)
            
            # Keywords  
            keyword_elems = soup.select('ol.rlist--inline li')
            keywords = [elem.get_text(strip=True) for elem in keyword_elems]
            
            # Publication year
            year = self._extract_year(soup)
            
            # Journal/Conference
            venue_elem = soup.find('span', class_='epub-section__title')
            venue = venue_elem.get_text(strip=True) if venue_elem else ""
            
            # Country (from first author affiliation)
            country = self._extract_country(soup)
            
            metadata = {
                'doi': doi,
                'title': title,
                'authors': authors,
                'abstract': abstract,
                'keywords': keywords,
                'year': year,
                'journal': venue,
                'country': country,
                'source': 'ACM Digital Library',
                'url': article_url,
                'scraped_at': time.time()
            }
            
            self.logger.info(f"✓ Extracted metadata for: {title[:50]}...")
            return metadata
            
        except Exception as e:
            self.logger.error(f"Metadata extraction failed: {e}")
            return None

    def _extract_year(self, soup: BeautifulSoup) -> int:
        """Extract publication year from various possible locations"""
        # Try multiple selectors for year
        year_selectors = [
            'span.CitationCoverDate',
            'span.epub-section__date', 
            '.issue-item__detail time'
        ]
        
        for selector in year_selectors:
            elem = soup.select_one(selector)
            if elem:
                text = elem.get_text()
                year_match = re.search(r'(\d{4})', text)
                if year_match:
                    return int(year_match.group(1))
        
        return 2024  # Default fallback

    def _extract_country(self, soup: BeautifulSoup) -> str:
        """Extract country from author affiliations"""
        try:
            # Look for affiliation information
            affiliation_elems = soup.select('li.loa__author-affiliation, .affiliation')
            
            for aff_elem in affiliation_elems:
                aff_text = aff_elem.get_text().strip()
                # Simple heuristic: country is usually the last part
                parts = [p.strip() for p in aff_text.split(',')]
                if parts:
                    potential_country = parts[-1]
                    # Basic country validation
                    if len(potential_country) > 2 and potential_country.isalpha():
                        return potential_country.title()
            
        except Exception as e:
            self.logger.debug(f"Country extraction failed: {e}")
        
        return "Unknown"

    def _save_raw_html(self, article_url: str, html_content: str):
        """Save raw HTML for debugging purposes"""
        try:
            # Create filename from URL
            filename = article_url.split('/')[-1] + '.html'
            if not filename.endswith('.html'):
                filename = f"{hash(article_url)}.html"
            
            filepath = os.path.join(RAW_HTML_DIR, filename)
            
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(html_content)
                
        except Exception as e:
            self.logger.debug(f"Failed to save raw HTML: {e}")

    def cleanup(self):
        """Close browser and cleanup resources"""
        if self.driver:
            try:
                self.driver.quit()
            except:
                pass
        self.logger.info("ACM scraper cleanup completed")

    def __del__(self):
        """Ensure cleanup on object destruction"""
        self.cleanup()
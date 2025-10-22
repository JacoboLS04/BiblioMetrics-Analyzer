from abc import ABC, abstractmethod
from typing import List, Dict, Optional
from src.utils.logger import get_logger

class BaseScraper(ABC):
    """
    Abstract base class for all scrapers.
    Defines the interface that all scrapers must implement.
    """

    def __init__(self):
        self.logger = get_logger(self.__class__.__name__)

    @abstractmethod
    def login(self, username: Optional[str] = None, password: Optional[str] = None) -> bool:
        """Login to the database if required"""
        pass

    @abstractmethod
    def search(self, query: str, max_results: int) -> List[str]:
        """Search for articles and return list of URLs"""
        pass

    @abstractmethod
    def download_article(self, article_url: str) -> Optional[Dict]:
        """Download and extract metadata from a single article"""
        pass

    @abstractmethod
    def cleanup(self):
        """Clean up resources (close browser, connections, etc.)"""
        pass

    def scrape(self, query: str, max_results: int) -> List[Dict]:
        """
        Main scraping method that orchestrates the entire process.
        This method is implemented in the base class and calls the abstract methods.
        """
        try:
            self.logger.info(f"Starting scraping process for query: '{query}'")
            
            # Login if required
            if not self.login():
                self.logger.warning("Login failed, continuing with anonymous access")
            
            # Search for articles
            article_urls = self.search(query, max_results)
            
            if not article_urls:
                self.logger.warning(f"No articles found for query: '{query}'")
                return []
            
            self.logger.info(f"Found {len(article_urls)} articles to download")
            
            # Download articles
            articles = []
            for i, url in enumerate(article_urls):
                try:
                    self.logger.info(f"Downloading article {i+1}/{len(article_urls)}: {url}")
                    article_data = self.download_article(url)
                    
                    if article_data:
                        articles.append(article_data)
                        self.logger.info(f"Successfully downloaded: {article_data.get('title', 'Unknown')[:50]}...")
                    else:
                        self.logger.warning(f"Failed to download article from: {url}")
                        
                except Exception as e:
                    self.logger.error(f"Error downloading article {url}: {e}")
                    continue
            
            self.logger.info(f"Scraping completed: {len(articles)} articles successfully downloaded")
            return articles
            
        except Exception as e:
            self.logger.error(f"Scraping process failed: {e}")
            return []
        
        finally:
            # Always cleanup
            try:
                self.cleanup()
            except Exception as e:
                self.logger.error(f"Cleanup failed: {e}")
        article_urls = self.search(query, max_results)
        
        # Download and extract metadata
        articles = []
        for url in article_urls:
            article_data = self.download_article(url)
            if article_data:
                articles.append(article_data)
        
        return articles

    def cleanup(self):
        """Cleanup resources (close browser, sessions, etc.)"""
        pass

import hashlib
from typing import List, Dict, Tuple
from fuzzywuzzy import fuzz
from src.utils.logger import get_logger
from config import DUPLICATE_THRESHOLD

class DataUnifier:
    """
    Unifies and deduplicates articles from multiple sources.
    
    Uses fuzzy string matching to detect duplicates by title similarity (~95%).
    Keeps the most complete record when duplicates are found.
    """

    def __init__(self):
        self.logger = get_logger("DataUnifier")

    def unify(self, articles: List[Dict]) -> Tuple[List[Dict], List[Dict]]:
        """
        Unify articles and remove duplicates.
        
        Args:
            articles: List of article dictionaries from scrapers
            
        Returns:
            Tuple of (unique_articles, removed_duplicates)
        """
        self.logger.info(f"Unifying {len(articles)} articles...")
        
        unified = []
        duplicates = []
        
        for article in articles:
            # Normalize title for comparison
            normalized_title = self._normalize_title(article.get('title', ''))
            
            # Check for duplicates
            is_duplicate, duplicate_index = self._find_duplicate(unified, normalized_title)
            
            if is_duplicate:
                # Keep the more complete record
                existing = unified[duplicate_index]
                if self._is_more_complete(article, existing):
                    duplicates.append(existing)
                    unified[duplicate_index] = article
                else:
                    duplicates.append(article)
                
                self.logger.debug(f"Duplicate found: {normalized_title[:50]}...")
            else:
                # Add unique article
                unified.append(article)
        
        self.logger.info(f"Unified: {len(unified)} unique, {len(duplicates)} duplicates")
        return unified, duplicates

    def _normalize_title(self, title: str) -> str:
        """Normalize title for comparison"""
        import re
        # Remove extra spaces, punctuation, convert to lowercase
        normalized = re.sub(r'[^\w\s]', '', title.lower())
        normalized = re.sub(r'\s+', ' ', normalized).strip()
        return normalized

    def _find_duplicate(self, unified_articles: List[Dict], title: str) -> Tuple[bool, int]:
        """Find if title matches existing article"""
        for i, existing in enumerate(unified_articles):
            existing_title = self._normalize_title(existing.get('title', ''))
            
            # Use fuzzy matching for similarity
            similarity = fuzz.ratio(title, existing_title) / 100.0
            
            if similarity >= DUPLICATE_THRESHOLD:
                return True, i
        
        return False, -1

    def _is_more_complete(self, article1: Dict, article2: Dict) -> bool:
        """Determine which article record is more complete"""
        score1 = self._completeness_score(article1)
        score2 = self._completeness_score(article2)
        return score1 > score2

    def _completeness_score(self, article: Dict) -> int:
        """Calculate completeness score based on available fields"""
        score = 0
        important_fields = ['doi', 'title', 'authors', 'abstract', 'keywords', 'year']
        
        for field in important_fields:
            value = article.get(field)
            if value:
                if isinstance(value, list):
                    score += len(value)
                elif isinstance(value, str) and value.strip():
                    score += len(value.split())
                else:
                    score += 1
        
        return score

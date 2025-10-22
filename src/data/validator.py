import re
from typing import Dict, List, Tuple
from src.utils.logger import get_logger

class DataValidator:
    """
    Validates article data quality and completeness.
    Identifies missing fields, invalid formats, encoding issues.
    """

    def __init__(self):
        self.logger = get_logger("DataValidator")
        self.required_fields = ['title', 'authors', 'abstract']
        self.optional_fields = ['doi', 'year', 'journal', 'keywords']

    def validate_articles(self, articles: List[Dict]) -> Tuple[List[Dict], List[Dict]]:
        """
        Validate articles and separate valid from invalid ones.
        
        Returns:
            Tuple of (valid_articles, invalid_articles)
        """
        valid = []
        invalid = []
        
        for article in articles:
            validation_result = self.validate_single_article(article)
            
            if validation_result['is_valid']:
                # Clean and normalize the article
                cleaned_article = self._clean_article(article)
                valid.append(cleaned_article)
            else:
                # Add validation errors to the article
                article['validation_errors'] = validation_result['errors']
                invalid.append(article)
        
        self.logger.info(f"Validated: {len(valid)} valid, {len(invalid)} invalid articles")
        return valid, invalid

    def validate_single_article(self, article: Dict) -> Dict:
        """Validate a single article and return validation result"""
        errors = []
        warnings = []
        
        # Check required fields
        for field in self.required_fields:
            if not article.get(field):
                errors.append(f"Missing required field: {field}")
            elif isinstance(article[field], str) and not article[field].strip():
                errors.append(f"Empty required field: {field}")
        
        # Validate title
        title = article.get('title', '')
        if title and len(title) < 10:
            warnings.append("Title suspiciously short")
        
        # Validate authors
        authors = article.get('authors', [])
        if isinstance(authors, list):
            if len(authors) == 0:
                errors.append("No authors provided")
            elif len(authors) > 20:
                warnings.append("Unusually high number of authors")
        
        # Validate year
        year = article.get('year')
        if year:
            if isinstance(year, str):
                year_match = re.search(r'(\d{4})', str(year))
                if year_match:
                    year_int = int(year_match.group(1))
                    if year_int < 1950 or year_int > 2030:
                        warnings.append(f"Year {year_int} seems unusual")
                else:
                    errors.append("Invalid year format")
        
        # Validate DOI format
        doi = article.get('doi', '')
        if doi and not self._is_valid_doi(doi):
            warnings.append("DOI format appears invalid")
        
        # Validate abstract length
        abstract = article.get('abstract', '')
        if abstract:
            if len(abstract) < 50:
                warnings.append("Abstract suspiciously short")
            elif len(abstract) > 10000:
                warnings.append("Abstract suspiciously long")
        
        return {
            'is_valid': len(errors) == 0,
            'errors': errors,
            'warnings': warnings
        }

    def _is_valid_doi(self, doi: str) -> bool:
        """Check if DOI format is valid"""
        # Basic DOI pattern: 10.xxxx/xxxxx
        doi_pattern = r'^10\.\d+/.+'
        return bool(re.match(doi_pattern, doi.strip()))

    def _clean_article(self, article: Dict) -> Dict:
        """Clean and normalize article data"""
        cleaned = article.copy()
        
        # Clean title
        if 'title' in cleaned:
            cleaned['title'] = self._clean_text(cleaned['title'])
        
        # Clean abstract
        if 'abstract' in cleaned:
            cleaned['abstract'] = self._clean_text(cleaned['abstract'])
        
        # Clean authors
        if 'authors' in cleaned and isinstance(cleaned['authors'], list):
            cleaned['authors'] = [self._clean_text(author) for author in cleaned['authors']]
        
        # Normalize year
        if 'year' in cleaned:
            year_match = re.search(r'(\d{4})', str(cleaned['year']))
            if year_match:
                cleaned['year'] = int(year_match.group(1))
        
        # Clean keywords
        if 'keywords' in cleaned and isinstance(cleaned['keywords'], list):
            cleaned['keywords'] = [kw.strip() for kw in cleaned['keywords'] if kw.strip()]
        
        return cleaned

    def _clean_text(self, text: str) -> str:
        """Clean and normalize text content"""
        if not text:
            return ""
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text.strip())
        
        # Fix encoding issues
        text = text.encode('utf-8', errors='ignore').decode('utf-8')
        
        # Remove common formatting artifacts
        text = re.sub(r'\n+', ' ', text)
        text = re.sub(r'\t+', ' ', text)
        
        return text.strip()

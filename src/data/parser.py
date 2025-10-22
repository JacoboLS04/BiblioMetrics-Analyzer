import rispy
import pybtex.database
from typing import Dict, List, Optional
import csv
import io
from src.utils.logger import get_logger

class BibliographicParser:
    """
    Parses bibliographic data from RIS, BibTeX, CSV formats.
    Converts to unified JSON structure for processing.
    """

    def __init__(self):
        self.logger = get_logger("BibliographicParser")

    def parse_ris(self, ris_content: str) -> List[Dict]:
        """Parse RIS format to unified structure"""
        try:
            entries = rispy.loads(ris_content)
            parsed = []
            
            for entry in entries:
                article = {
                    'title': entry.get('title', ''),
                    'authors': entry.get('authors', []),
                    'abstract': entry.get('abstract', ''),
                    'year': entry.get('year', ''),
                    'journal': entry.get('journal_name', ''),
                    'doi': entry.get('doi', ''),
                    'keywords': entry.get('keywords', []),
                    'source': 'RIS_Import'
                }
                parsed.append(article)
            
            self.logger.info(f"Parsed {len(parsed)} entries from RIS")
            return parsed
            
        except Exception as e:
            self.logger.error(f"RIS parsing failed: {e}")
            return []

    def parse_bibtex(self, bibtex_content: str) -> List[Dict]:
        """Parse BibTeX format to unified structure"""
        try:
            bib_database = pybtex.database.parse_string(bibtex_content, 'bibtex')
            parsed = []
            
            for entry in bib_database.entries.values():
                article = {
                    'title': entry.fields.get('title', ''),
                    'authors': self._extract_bibtex_authors(entry),
                    'abstract': entry.fields.get('abstract', ''),
                    'year': entry.fields.get('year', ''),
                    'journal': entry.fields.get('journal', ''),
                    'doi': entry.fields.get('doi', ''),
                    'keywords': entry.fields.get('keywords', '').split(','),
                    'source': 'BibTeX_Import'
                }
                parsed.append(article)
            
            self.logger.info(f"Parsed {len(parsed)} entries from BibTeX")
            return parsed
            
        except Exception as e:
            self.logger.error(f"BibTeX parsing failed: {e}")
            return []

    def parse_csv(self, csv_content: str) -> List[Dict]:
        """Parse CSV format to unified structure"""
        try:
            reader = csv.DictReader(io.StringIO(csv_content))
            parsed = []
            
            for row in reader:
                article = {
                    'title': row.get('Title', ''),
                    'authors': row.get('Authors', '').split(';'),
                    'abstract': row.get('Abstract', ''),
                    'year': row.get('Year', ''),
                    'journal': row.get('Journal', ''),
                    'doi': row.get('DOI', ''),
                    'keywords': row.get('Keywords', '').split(','),
                    'source': 'CSV_Import'
                }
                parsed.append(article)
            
            self.logger.info(f"Parsed {len(parsed)} entries from CSV")
            return parsed
            
        except Exception as e:
            self.logger.error(f"CSV parsing failed: {e}")
            return []

    def _extract_bibtex_authors(self, entry) -> List[str]:
        """Extract author names from BibTeX entry"""
        try:
            if 'author' in entry.persons:
                authors = []
                for person in entry.persons['author']:
                    name = f"{' '.join(person.first_names)} {' '.join(person.last_names)}"
                    authors.append(name.strip())
                return authors
        except:
            pass
        return []

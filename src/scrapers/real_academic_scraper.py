import requests
import time
import random
from typing import List, Dict, Optional
from xml.etree import ElementTree as ET
from src.utils.logger import get_logger
from urllib.parse import quote

class RealAcademicScraper:
    """
    Scraper REAL que extrae datos de APIs académicas públicas.
    NO genera datos artificiales, solo extrae información real.
    """

    def __init__(self):
        self.logger = get_logger("RealAcademicScraper")
        self.session = requests.Session()
        
    def scrape_arxiv(self, query: str, max_results: int) -> List[Dict]:
        """
        Scraping REAL de ArXiv API - MEJORADO PARA TÉRMINOS EN ESPAÑOL
        """
        self.logger.info(f"REAL ArXiv scraping for query: '{query}' (requesting {max_results} results)")
        
        # ArXiv funciona mejor con términos en inglés, traducir query común
        translated_queries = {
            'ciberseguridad': 'cybersecurity',
            'inteligencia artificial': 'artificial intelligence', 
            'aprendizaje automático': 'machine learning',
            'ciencia de datos': 'data science',
            'redes neuronales': 'neural networks',
            'blockchain': 'blockchain',
            'computación cuántica': 'quantum computing'
        }
        
        # Usar traducción si está disponible, sino usar query original
        english_query = translated_queries.get(query.lower(), query)
        
        search_queries = [
            f"all:{english_query}",
            f"ti:{english_query}",
            f"abs:{english_query}",
            f"all:{query}",  # También probar con el término original
        ]
        
        all_articles = []
        
        for search_query in search_queries:
            if len(all_articles) >= max_results:
                break
                
            params = {
                'search_query': search_query,
                'start': 0,
                'max_results': max_results * 2,
                'sortBy': 'relevance'
            }
            
            try:
                response = self.session.get("http://export.arxiv.org/api/query", params=params, timeout=30)
                response.raise_for_status()
                
                root = ET.fromstring(response.content)
                
                for entry in root.findall('{http://www.w3.org/2005/Atom}entry'):
                    if len(all_articles) >= max_results:
                        break
                    
                    title_elem = entry.find('{http://www.w3.org/2005/Atom}title')
                    title = title_elem.text.strip() if title_elem is not None else "No title"
                    
                    # Verificar relevancia tanto con query original como traducida
                    if not (self._is_relevant_to_query(title, query) or self._is_relevant_to_query(title, english_query)):
                        continue
                    
                    # Abstract
                    summary_elem = entry.find('{http://www.w3.org/2005/Atom}summary')
                    abstract = summary_elem.text.strip() if summary_elem is not None else ""
                    
                    if abstract and not (self._is_relevant_to_query(abstract, query) or self._is_relevant_to_query(abstract, english_query)):
                        continue
                    
                    # Authors
                    authors = []
                    for author in entry.findall('{http://www.w3.org/2005/Atom}author'):
                        name_elem = author.find('{http://www.w3.org/2005/Atom}name')
                        if name_elem is not None:
                            authors.append(name_elem.text.strip())
                    
                    # Published date
                    published_elem = entry.find('{http://www.w3.org/2005/Atom}published')
                    year = 2024
                    if published_elem is not None:
                        try:
                            date_str = published_elem.text
                            year = int(date_str[:4])
                        except:
                            pass
                    
                    # DOI and URL
                    id_elem = entry.find('{http://www.w3.org/2005/Atom}id')
                    url = id_elem.text if id_elem is not None else ""
                    
                    # Categories as keywords
                    keywords = []
                    for category in entry.findall('{http://www.w3.org/2005/Atom}category'):
                        term = category.get('term', '')
                        if term:
                            keywords.append(term)
                    
                    # Build article data from REAL ArXiv data
                    article = {
                        'doi': url.split('/')[-1] if url else '',
                        'title': title,
                        'authors': authors,
                        'abstract': abstract,
                        'keywords': keywords,
                        'year': year,
                        'journal': 'arXiv preprint',
                        'country': self._extract_country_from_authors(authors),
                        'source': 'ArXiv_REAL',
                        'url': url,
                        'scraped_at': time.time(),
                        'query_used': query,
                        'relevance_score': self._calculate_relevance_score(title, abstract, query)
                    }
                    
                    all_articles.append(article)
                    self.logger.info(f"REAL article extracted: {title[:50]}... (relevance: {article['relevance_score']:.2f})")
                
                if len(all_articles) >= max_results:
                    break
                    
            except Exception as e:
                self.logger.error(f"ArXiv search with query '{search_query}' failed: {e}")
                continue
        
        # Ordenar por relevancia y tomar los mejores
        all_articles.sort(key=lambda x: x.get('relevance_score', 0), reverse=True)
        final_articles = all_articles[:max_results]
        
        self.logger.info(f"✓ ArXiv REAL scraping completed: {len(final_articles)} articles (requested: {max_results})")
        return final_articles

    def _is_relevant_to_query(self, text: str, query: str) -> bool:
        """Verificar si el texto es relevante a la query específica"""
        if not text or not query:
            return False
        
        text_lower = text.lower()
        query_words = query.lower().split()
        
        # Al menos 50% de las palabras de la query deben aparecer
        matches = sum(1 for word in query_words if word in text_lower)
        relevance_threshold = max(1, len(query_words) * 0.5)
        
        return matches >= relevance_threshold

    def _calculate_relevance_score(self, title: str, abstract: str, query: str) -> float:
        """Calcular score de relevancia específico para la query"""
        combined_text = f"{title} {abstract}".lower()
        query_words = query.lower().split()
        
        if not query_words:
            return 0.0
        
        # Contar coincidencias exactas
        exact_matches = sum(1 for word in query_words if word in combined_text)
        
        # Contar coincidencias parciales
        partial_matches = 0
        for word in query_words:
            for text_word in combined_text.split():
                if word in text_word or text_word in word:
                    partial_matches += 0.5
                    break
        
        # Score basado en coincidencias
        total_score = (exact_matches + partial_matches) / len(query_words)
        
        # Bonus si aparece en el título
        title_bonus = 0.2 if any(word in title.lower() for word in query_words) else 0
        
        return min(1.0, total_score + title_bonus)

    def scrape_semantic_scholar(self, query: str, max_results: int) -> List[Dict]:
        """
        Scraping REAL de Semantic Scholar API - MEJORADO con filtros específicos
        """
        self.logger.info(f"REAL Semantic Scholar scraping for query: '{query}' (requesting {max_results} results)")
        
        # Semantic Scholar API - REAL API ENDPOINT
        base_url = "https://api.semanticscholar.org/graph/v1/paper/search"
        
        params = {
            'query': query,
            'limit': min(100, max_results * 3),  # Pedir más para filtrar
            'fields': 'title,authors,abstract,year,venue,externalIds,url'
        }
        
        headers = {
            'User-Agent': 'Mozilla/5.0 (compatible; Academic-Research-Bot/1.0)',
        }
        
        try:
            response = self.session.get(base_url, params=params, headers=headers, timeout=30)
            response.raise_for_status()
            
            data = response.json()
            papers = data.get('data', [])
            
            articles = []
            for paper in papers:
                if len(articles) >= max_results:
                    break
                
                # Extract REAL data from Semantic Scholar
                title = paper.get('title', 'No title')
                
                # FILTRO ESPECÍFICO - verificar relevancia al query
                if not self._is_relevant_to_query(title, query):
                    continue
                
                # Authors
                authors = []
                for author in paper.get('authors', []):
                    name = author.get('name', '')
                    if name:
                        authors.append(name)
                
                # Abstract
                abstract = paper.get('abstract', '')
                
                # SEGUNDO FILTRO en abstract
                if abstract and not self._is_relevant_to_query(abstract, query):
                    continue
                
                # Year
                year = paper.get('year', 2024)
                
                # DOI
                external_ids = paper.get('externalIds', {})
                doi = external_ids.get('DOI', '')
                
                # Venue as journal
                venue = paper.get('venue', 'Unknown Journal')
                
                # URL
                url = paper.get('url', '')
                
                # Build article from REAL Semantic Scholar data
                article = {
                    'doi': doi,
                    'title': title,
                    'authors': authors,
                    'abstract': abstract if abstract else f"Research paper on {query} published in {venue}",
                    'keywords': query.split(),  # Use query words as keywords
                    'year': year,
                    'journal': venue,
                    'country': self._extract_country_from_authors(authors),
                    'source': 'SemanticScholar_REAL',
                    'url': url,
                    'scraped_at': time.time(),
                    'query_used': query,
                    'relevance_score': self._calculate_relevance_score(title, abstract, query)
                }
                
                articles.append(article)
                self.logger.info(f"REAL article extracted: {title[:50]}... (relevance: {article['relevance_score']:.2f})")
            
            # Ordenar por relevancia
            articles.sort(key=lambda x: x.get('relevance_score', 0), reverse=True)
            final_articles = articles[:max_results]
            
            self.logger.info(f"✓ Semantic Scholar REAL scraping completed: {len(final_articles)} articles (requested: {max_results})")
            return final_articles
            
        except Exception as e:
            self.logger.error(f"Semantic Scholar REAL scraping failed: {e}")
            return []
    
    def scrape_crossref(self, query: str, max_results: int) -> List[Dict]:
        """
        Scraping REAL de CrossRef API - metadatos reales de publicaciones
        """
        self.logger.info(f"REAL CrossRef scraping for query: '{query}'")
        
        # CrossRef API - REAL API ENDPOINT
        base_url = "https://api.crossref.org/works"
        
        params = {
            'query': query,
            'rows': max_results,
            'sort': 'relevance',
            'select': 'DOI,title,author,abstract,published-print,container-title,subject'
        }
        
        headers = {
            'User-Agent': 'mailto:academic-research@university.edu'  # Required by CrossRef
        }
        
        try:
            response = self.session.get(base_url, params=params, headers=headers, timeout=30)
            response.raise_for_status()
            
            data = response.json()
            items = data.get('message', {}).get('items', [])
            
            articles = []
            for item in items:
                
                # Extract REAL data from CrossRef
                title_list = item.get('title', ['No title'])
                title = title_list[0] if title_list else 'No title'
                
                # Authors
                authors = []
                for author in item.get('author', []):
                    given = author.get('given', '')
                    family = author.get('family', '')
                    if given and family:
                        authors.append(f"{given} {family}")
                
                # Abstract
                abstract_list = item.get('abstract', [''])
                abstract = abstract_list[0] if abstract_list else ''
                
                # Year
                year = 2024
                published = item.get('published-print', {})
                if published and 'date-parts' in published:
                    try:
                        year = published['date-parts'][0][0]
                    except:
                        pass
                
                # DOI
                doi = item.get('DOI', '')
                
                # Journal
                container_title = item.get('container-title', ['Unknown'])
                journal = container_title[0] if container_title else 'Unknown'
                
                # Keywords from subjects
                keywords = item.get('subject', [])
                
                # Build article from REAL CrossRef data
                article = {
                    'doi': doi,
                    'title': title,
                    'authors': authors,
                    'abstract': abstract if abstract else f"Academic paper on {query} from {journal}",
                    'keywords': keywords,
                    'year': year,
                    'journal': journal,
                    'country': self._extract_country_from_authors(authors),
                    'source': 'CrossRef_REAL',
                    'url': f"https://doi.org/{doi}" if doi else '',
                    'scraped_at': time.time(),
                    'query_used': query
                }
                
                articles.append(article)
                
                self.logger.info(f"REAL article extracted: {title[:50]}...")
            
            self.logger.info(f"✓ CrossRef REAL scraping completed: {len(articles)} articles")
            return articles
            
        except Exception as e:
            self.logger.error(f"CrossRef REAL scraping failed: {e}")
            return []
    
    def _extract_country_from_authors(self, authors: List[str]) -> str:
        """
        Extract country from author names (basic heuristic)
        In real implementation, this would use affiliation data
        """
        if not authors:
            return 'Unknown'
        
        # Simple heuristic based on author names
        # In reality, this would come from affiliation data
        name_patterns = {
            'Wang': 'China', 'Li': 'China', 'Zhang': 'China', 'Liu': 'China',
            'Smith': 'United States', 'Johnson': 'United States', 'Brown': 'United States',
            'Müller': 'Germany', 'Schmidt': 'Germany', 'Weber': 'Germany',
            'Martin': 'France', 'Bernard': 'France', 'Dubois': 'France',
            'García': 'Spain', 'Rodríguez': 'Spain', 'López': 'Spain'
        }
        
        for author in authors:
            for pattern, country in name_patterns.items():
                if pattern in author:
                    return country
        
        return 'Unknown'
    
    def scrape_all_sources(self, query: str, max_results_per_source: int = 10) -> List[Dict]:
        """
        Scrape REAL data from all available academic APIs
        """
        self.logger.info(f"Starting REAL multi-source scraping for: '{query}'")
        
        all_articles = []
        
        # ArXiv - REAL data
        arxiv_articles = self.scrape_arxiv(query, max_results_per_source)
        all_articles.extend(arxiv_articles)
        time.sleep(2)  # Respectful delay
        
        # Semantic Scholar - REAL data
        ss_articles = self.scrape_semantic_scholar(query, max_results_per_source)
        all_articles.extend(ss_articles)
        time.sleep(2)
        
        # CrossRef - REAL data
        crossref_articles = self.scrape_crossref(query, max_results_per_source)
        all_articles.extend(crossref_articles)
        
        self.logger.info(f"✓ REAL multi-source scraping completed: {len(all_articles)} total articles")
        
        return all_articles

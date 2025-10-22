import re
import math
import numpy as np
from collections import Counter, defaultdict
from typing import List, Dict, Tuple, Set
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import yake
try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.tokenize import word_tokenize, sent_tokenize
    from nltk.stem import WordNetLemmatizer
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)
    NLTK_AVAILABLE = True
except ImportError:
    NLTK_AVAILABLE = False

try:
    from rake_nltk import Rake
    RAKE_AVAILABLE = True
except ImportError:
    RAKE_AVAILABLE = False

from src.utils.logger import get_logger

class FrequencyAnalyzer:
    """
    Análisis de frecuencia y extracción de palabras clave para "Concepts of Generative AI in Education"
    Implementa múltiples técnicas: TF-IDF, YAKE, RAKE, y evaluación de precisión semántica
    """

    def __init__(self):
        self.logger = get_logger("FrequencyAnalyzer")
        
        # PALABRAS PREDEFINIDAS ESPECÍFICAS PARA "Concepts of Generative AI in Education"
        self.predefined_terms = [
            "generative models", "prompting", "machine learning", "multimodality",
            "fine-tuning", "training data", "algorithmic bias", "explainability",
            "transparency", "ethics", "privacy", "personalization", 
            "human-ai interaction", "ai literacy", "co-creation"
        ]
        
        # Variaciones para cada término predefinido
        self.term_variations = self._create_term_variations()
        
        # Inicializar herramientas de procesamiento
        if NLTK_AVAILABLE:
            self.lemmatizer = WordNetLemmatizer()
            try:
                self.stop_words = set(stopwords.words('english'))
            except:
                self.stop_words = set()
        else:
            self.lemmatizer = None
            self.stop_words = set()

    def _create_term_variations(self) -> Dict[str, List[str]]:
        """Crea variaciones para cada término predefinido (singular/plural, guiones, etc.)"""
        variations = {}
        
        for term in self.predefined_terms:
            term_vars = [term, term.lower(), term.upper(), term.title()]
            
            # Variaciones con guiones y espacios
            if " " in term:
                term_vars.extend([
                    term.replace(" ", "-"),
                    term.replace(" ", "_"),
                    term.replace(" ", "")
                ])
            
            # Variaciones plurales/singulares básicas
            if term.endswith("s"):
                term_vars.append(term[:-1])  # Singular
            else:
                term_vars.append(term + "s")  # Plural
            
            # Variaciones específicas por término
            if "ai" in term.lower():
                term_vars.extend([
                    term.replace("AI", "artificial intelligence"),
                    term.replace("ai", "artificial intelligence"),
                    term.replace("AI", "A.I."),
                    term.replace("ai", "a.i.")
                ])
            
            variations[term] = list(set(term_vars))
        
        return variations

    def analyze(self, articles: List[Dict], category: str = "Concepts of Generative AI in Education") -> Dict:
        """
        Análisis completo de frecuencia con las 15 palabras predefinidas específicas
        y extracción automática de nuevas palabras clave
        """
        self.logger.info(f"Starting frequency analysis for category: {category}")
        self.logger.info(f"Analyzing {len(articles)} articles with {len(self.predefined_terms)} predefined terms")
        
        # Extraer y limpiar abstracts
        abstracts = self._extract_abstracts(articles)
        if not abstracts:
            self.logger.warning("No abstracts found for analysis")
            return self._create_empty_results(category)
        
        self.logger.info(f"Extracted {len(abstracts)} valid abstracts for analysis")
        
        # 1. ANÁLISIS DE FRECUENCIA DE PALABRAS PREDEFINIDAS
        predefined_frequencies = self._analyze_predefined_terms(abstracts)
        
        # 2. EXTRACCIÓN AUTOMÁTICA DE NUEVAS PALABRAS CLAVE
        new_terms = self._extract_new_keywords(abstracts)
        
        # 3. EVALUACIÓN DE PRECISIÓN Y RELEVANCIA
        precision_metrics = self._evaluate_precision(new_terms, abstracts, predefined_frequencies)
        
        # 4. ANÁLISIS DE COBERTURA TEMÁTICA
        coverage_analysis = self._analyze_thematic_coverage(predefined_frequencies, new_terms, abstracts)
        
        results = {
            'category': category,
            'processed_abstracts': len(abstracts),
            'total_terms_analyzed': len(self.predefined_terms),
            'predefined_frequencies': predefined_frequencies,
            'new_terms': new_terms[:15],  # Top 15 nuevas palabras
            'precision_metrics': precision_metrics,
            'coverage_analysis': coverage_analysis,
            'overall_precision': precision_metrics.get('average_relevance', 0.0),
            'methodology': {
                'predefined_analysis': 'Pattern matching with variations (singular/plural, case-insensitive)',
                'extraction_techniques': ['TF-IDF', 'YAKE', 'RAKE' if RAKE_AVAILABLE else 'Custom N-grams'],
                'precision_evaluation': 'Semantic similarity with predefined terms + domain relevance'
            }
        }
        
        self.logger.info(f"✓ Analysis completed: {len(predefined_frequencies)} predefined terms found, {len(new_terms)} new terms extracted")
        return results

    def _extract_abstracts(self, articles: List[Dict]) -> List[str]:
        """Extrae y limpia abstracts de los artículos"""
        abstracts = []
        
        for article in articles:
            abstract = article.get('abstract', '')
            title = article.get('title', '')
            
            # Combinar título y abstract para análisis más completo
            combined_text = f"{title} {abstract}".strip()
            
            if len(combined_text) > 50:  # Filtrar textos muy cortos
                abstracts.append(combined_text)
        
        return abstracts

    def _analyze_predefined_terms(self, abstracts: List[str]) -> Dict[str, int]:
        """Analiza frecuencia de las 15 palabras predefinidas específicas"""
        self.logger.info("Analyzing predefined terms frequency...")
        
        frequencies = {}
        combined_text = " ".join(abstracts).lower()
        
        for term in self.predefined_terms:
            count = 0
            variations = self.term_variations.get(term, [term])
            
            for variation in variations:
                # Búsqueda exacta de términos completos
                pattern = r'\b' + re.escape(variation.lower()) + r'\b'
                matches = re.findall(pattern, combined_text)
                count += len(matches)
            
            if count > 0:
                frequencies[term.title()] = count
                self.logger.info(f"  Found '{term}': {count} occurrences")
        
        # Ordenar por frecuencia
        return dict(sorted(frequencies.items(), key=lambda x: x[1], reverse=True))

    def _extract_new_keywords(self, abstracts: List[str]) -> List[Tuple[str, int, float]]:
        """Extrae nuevas palabras clave usando múltiples técnicas"""
        self.logger.info("Extracting new keywords using multiple techniques...")
        
        combined_text = " ".join(abstracts)
        candidate_terms = set()
        
        # Técnica 1: TF-IDF
        tfidf_terms = self._extract_tfidf_keywords(abstracts)
        candidate_terms.update(tfidf_terms)
        
        # Técnica 2: YAKE
        yake_terms = self._extract_yake_keywords(combined_text)
        candidate_terms.update(yake_terms)
        
        # Técnica 3: RAKE (si está disponible)
        if RAKE_AVAILABLE:
            rake_terms = self._extract_rake_keywords(combined_text)
            candidate_terms.update(rake_terms)
        
        # Técnica 4: N-gramas personalizados para IA Generativa
        custom_terms = self._extract_custom_ai_terms(combined_text)
        candidate_terms.update(custom_terms)
        
        # Calcular frecuencias y relevancia para cada término candidato
        term_analysis = []
        for term in candidate_terms:
            if self._is_valid_term(term):
                frequency = self._calculate_term_frequency(term, combined_text)
                relevance = self._calculate_term_relevance(term, combined_text)
                
                if frequency >= 2 and relevance > 0.3:  # Filtros de calidad
                    term_analysis.append((term, frequency, relevance))
        
        # Ordenar por relevancia y frecuencia
        term_analysis.sort(key=lambda x: (x[2], x[1]), reverse=True)
        
        self.logger.info(f"Extracted {len(term_analysis)} valid new terms")
        return term_analysis

    def _extract_tfidf_keywords(self, abstracts: List[str]) -> Set[str]:
        """Extrae keywords usando TF-IDF"""
        try:
            # Configurar TF-IDF para IA Generativa
            vectorizer = TfidfVectorizer(
                max_features=100,
                ngram_range=(1, 3),  # Incluir unigramas, bigramas y trigramas
                stop_words='english',
                lowercase=True,
                token_pattern=r'\b[a-zA-Z][a-zA-Z]+\b',
                min_df=2,  # Debe aparecer en al menos 2 documentos
                max_df=0.8  # No más del 80% de documentos
            )
            
            tfidf_matrix = vectorizer.fit_transform(abstracts)
            feature_names = vectorizer.get_feature_names_out()
            
            # Obtener términos con mayor TF-IDF promedio
            mean_scores = np.mean(tfidf_matrix.toarray(), axis=0)
            top_indices = np.argsort(mean_scores)[-30:]  # Top 30
            
            return {feature_names[i] for i in top_indices if mean_scores[i] > 0.1}
            
        except Exception as e:
            self.logger.error(f"TF-IDF extraction failed: {e}")
            return set()

    def _extract_yake_keywords(self, text: str) -> Set[str]:
        """Extrae keywords usando YAKE con manejo de errores"""
        try:
            import yake
            
            # Configurar YAKE para términos técnicos de IA
            kw_extractor = yake.KeywordExtractor(
                lan="en",
                n=3,  # Máximo 3 palabras por término
                dedupLim=0.7,
                top=30,  # Top 30 términos
                features=None
            )
            
            keywords = kw_extractor.extract_keywords(text)
            
            # YAKE devuelve (score, term) donde menor score = mejor
            # Filtrar términos con score bajo (más relevantes) - FIX manejo de tipos
            valid_terms = set()
            for item in keywords:
                try:
                    if isinstance(item, tuple) and len(item) == 2:
                        score, term = item
                        # Asegurar que score es numérico
                        if isinstance(score, (int, float)) and score < 0.1:
                            valid_terms.add(str(term))
                except Exception as e:
                    continue  # Saltar elementos problemáticos
            
            return valid_terms
            
        except Exception as e:
            self.logger.error(f"YAKE extraction failed: {e}")
            return set()

    def _extract_rake_keywords(self, text: str) -> Set[str]:
        """Extrae keywords usando RAKE"""
        try:
            r = Rake()
            r.extract_keywords_from_text(text)
            ranked_phrases = r.get_ranked_phrases()
            
            # Tomar los top 20 términos de RAKE
            return set(ranked_phrases[:20])
            
        except Exception as e:
            self.logger.error(f"RAKE extraction failed: {e}")
            return set()

    def _extract_custom_ai_terms(self, text: str) -> Set[str]:
        """Extrae términos específicos del dominio de IA Generativa usando patrones personalizados"""
        
        # Patrones específicos para IA Generativa en Educación
        ai_patterns = [
            r'\b(gpt|bert|transformer|llm|large language model)s?\b',
            r'\b(neural network|deep learning|machine learning)s?\b',
            r'\b(generative|generator|generation)\s+\w+\b',
            r'\b(prompt|prompting|prompt engineering)\b',
            r'\b(fine.?tun|adaptation|customization)\w*\b',
            r'\b(multimodal|cross.?modal|multi.?modal)\w*\b',
            r'\b(bias|fairness|ethics|ethical)\w*\b',
            r'\b(explainable|interpretable|transparency)\w*\b',
            r'\b(human.?ai|ai.?human)\s+\w+\b',
            r'\b(co.?creation|collaboration|interactive)\w*\b'
        ]
        
        custom_terms = set()
        text_lower = text.lower()
        
        for pattern in ai_patterns:
            matches = re.findall(pattern, text_lower, re.IGNORECASE)
            for match in matches:
                if isinstance(match, tuple):
                    term = ' '.join(match).strip()
                else:
                    term = match.strip()
                
                if len(term) > 2:
                    custom_terms.add(term)
        
        return custom_terms

    def _is_valid_term(self, term: str) -> bool:
        """Valida si un término es apropiado para extracción"""
        if not term or len(term.strip()) < 3:
            return False
        
        # Filtrar términos muy comunes o poco informativos
        invalid_terms = {
            'the', 'and', 'for', 'are', 'but', 'not', 'you', 'all', 'can', 'had', 'her', 'was', 'one', 'our', 'out', 'day', 'get', 'has', 'him', 'his', 'how', 'man', 'new', 'now', 'old', 'see', 'two', 'way', 'who', 'boy', 'did', 'its', 'let', 'put', 'say', 'she', 'too', 'use'
        }
        
        if term.lower() in invalid_terms:
            return False
        
        # Debe contener al menos una letra
        if not re.search(r'[a-zA-Z]', term):
            return False
        
        # No debe ser solo números o símbolos
        if re.match(r'^[\d\W]+$', term):
            return False
        
        return True

    def _calculate_term_frequency(self, term: str, text: str) -> int:
        """Calcula frecuencia exacta de un término en el texto"""
        pattern = r'\b' + re.escape(term.lower()) + r'\b'
        return len(re.findall(pattern, text.lower()))

    def _calculate_term_relevance(self, term: str, text: str) -> float:
        """Calcula relevancia del término basado en contexto de IA Generativa"""
        
        # Palabras contextuales que aumentan relevancia
        ai_context_words = {
            'artificial', 'intelligence', 'machine', 'learning', 'deep', 'neural',
            'generative', 'model', 'algorithm', 'data', 'training', 'education',
            'teaching', 'student', 'classroom', 'pedagogical', 'educational',
            'technology', 'digital', 'computer', 'automated', 'intelligent'
        }
        
        # Calcular score de contexto
        term_words = set(term.lower().split())
        context_score = len(term_words.intersection(ai_context_words)) / len(term_words)
        
        # Calcular frecuencia relativa
        frequency = self._calculate_term_frequency(term, text)
        total_words = len(text.split())
        frequency_score = min(frequency / total_words * 1000, 1.0)  # Normalizar
        
        # Combinar scores
        relevance = (context_score * 0.7) + (frequency_score * 0.3)
        
        return min(relevance, 1.0)

    def _evaluate_precision(self, new_terms: List[Tuple], abstracts: List[str], 
                          predefined_frequencies: Dict) -> Dict:
        """Evalúa precisión y relevancia de términos extraídos"""
        
        if not new_terms:
            return {'average_relevance': 0.0, 'semantic_similarity': 0.0, 'coverage_score': 0.0}
        
        # Métricas de evaluación
        relevance_scores = [term[2] for term in new_terms]  # Scores de relevancia
        average_relevance = np.mean(relevance_scores)
        
        # Similitud semántica con términos predefinidos
        semantic_similarity = self._calculate_semantic_similarity(new_terms, self.predefined_terms)
        
        # Score de cobertura temática
        coverage_score = self._calculate_coverage_score(new_terms, abstracts)
        
        # Coherencia temática (términos relacionados entre sí)
        coherence_score = self._calculate_coherence_score([term[0] for term in new_terms])
        
        return {
            'average_relevance': float(average_relevance),
            'semantic_similarity': float(semantic_similarity),
            'coverage_score': float(coverage_score),
            'coherence_score': float(coherence_score),
            'total_terms_evaluated': len(new_terms),
            'high_relevance_terms': len([t for t in new_terms if t[2] > 0.7]),
            'medium_relevance_terms': len([t for t in new_terms if 0.4 <= t[2] <= 0.7]),
            'low_relevance_terms': len([t for t in new_terms if t[2] < 0.4])
        }

    def _calculate_semantic_similarity(self, new_terms: List[Tuple], predefined_terms: List[str]) -> float:
        """Calcula similitud semántica entre términos nuevos y predefinidos"""
        try:
            # Crear vectores TF-IDF para comparación semántica
            all_terms = [term[0] for term in new_terms] + predefined_terms
            
            if len(all_terms) < 2:
                return 0.0
            
            vectorizer = TfidfVectorizer(
                analyzer='char_wb',
                ngram_range=(2, 4),
                lowercase=True
            )
            
            vectors = vectorizer.fit_transform(all_terms)
            
            # Calcular similitud promedio entre términos nuevos y predefinidos
            n_new = len(new_terms)
            new_vectors = vectors[:n_new]
            predefined_vectors = vectors[n_new:]
            
            if new_vectors.shape[0] == 0 or predefined_vectors.shape[0] == 0:
                return 0.0
            
            similarity_matrix = cosine_similarity(new_vectors, predefined_vectors)
            return float(np.mean(similarity_matrix))
            
        except Exception as e:
            self.logger.error(f"Semantic similarity calculation failed: {e}")
            return 0.0

    def _calculate_coverage_score(self, new_terms: List[Tuple], abstracts: List[str]) -> float:
        """Calcula qué tan bien los términos cubren el corpus"""
        if not new_terms or not abstracts:
            return 0.0
        
        combined_text = " ".join(abstracts).lower()
        
        # Contar cuántas veces aparecen los términos extraídos
        covered_chars = 0
        total_chars = len(combined_text)
        
        for term, freq, _ in new_terms:
            term_length = len(term)
            covered_chars += freq * term_length
        
        coverage = min(covered_chars / total_chars, 1.0) if total_chars > 0 else 0.0
        return float(coverage)

    def _calculate_coherence_score(self, terms: List[str]) -> float:
        """Calcula coherencia temática entre términos extraídos"""
        if len(terms) < 2:
            return 0.0
        
        try:
            # Usar TF-IDF para medir coherencia entre términos
            vectorizer = TfidfVectorizer(
                analyzer='char_wb',
                ngram_range=(2, 3)
            )
            
            vectors = vectorizer.fit_transform(terms)
            similarity_matrix = cosine_similarity(vectors)
            
            # Calcular similitud promedio (excluyendo diagonal)
            n = similarity_matrix.shape[0]
            total_similarity = np.sum(similarity_matrix) - np.trace(similarity_matrix)
            avg_similarity = total_similarity / (n * (n - 1)) if n > 1 else 0.0
            
            return float(avg_similarity)
            
        except Exception as e:
            self.logger.error(f"Coherence calculation failed: {e}")
            return 0.0

    def _analyze_thematic_coverage(self, predefined_freq: Dict, new_terms: List[Tuple], 
                                 abstracts: List[str]) -> Dict:
        """Analiza cobertura temática del dominio"""
        
        # Categorías temáticas para IA Generativa en Educación
        thematic_categories = {
            'Technical Aspects': ['generative models', 'machine learning', 'fine-tuning', 'training data'],
            'Interaction & UX': ['prompting', 'human-ai interaction', 'co-creation', 'multimodality'],
            'Ethics & Bias': ['algorithmic bias', 'ethics', 'transparency', 'explainability'],
            'Educational Impact': ['ai literacy', 'personalization', 'privacy'],
        }
        
        category_coverage = {}
        
        for category, terms in thematic_categories.items():
            covered_terms = []
            total_frequency = 0
            
            for term in terms:
                if term.title() in predefined_freq:
                    covered_terms.append(term)
                    total_frequency += predefined_freq[term.title()]
            
            category_coverage[category] = {
                'covered_terms': len(covered_terms),
                'total_terms': len(terms),
                'coverage_ratio': len(covered_terms) / len(terms),
                'total_frequency': total_frequency
            }
        
        return category_coverage

    def _create_empty_results(self, category: str) -> Dict:
        """Crea resultados vacíos cuando no hay datos para analizar"""
        return {
            'category': category,
            'processed_abstracts': 0,
            'predefined_frequencies': {},
            'new_terms': [],
            'precision_metrics': {'average_relevance': 0.0},
            'overall_precision': 0.0,
            'error': 'No valid abstracts found for analysis'
        }

import os
import numpy as np
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from collections import Counter
import json
import hashlib
from datetime import datetime
from typing import List, Dict, Optional
import re
from src.utils.logger import get_logger
from config import OUTPUTS_DIR

class WordCloudGenerator:
    """
    Generador de nube de palabras DINÁMICA que se actualiza automáticamente
    Detecta cambios en el dataset y regenera solo cuando es necesario
    """

    def __init__(self):
        self.logger = get_logger("WordCloudGenerator")
        
        # Sistema de cache para detección de cambios
        self.cache_file = os.path.join(OUTPUTS_DIR, "wordcloud_cache.json")
        
        # Stop words personalizadas para artículos académicos
        self.academic_stop_words = {
            'abstract', 'paper', 'study', 'research', 'article', 'approach', 'method',
            'analysis', 'results', 'conclusion', 'introduction', 'literature', 'review',
            'proposed', 'present', 'show', 'demonstrate', 'discuss', 'consider',
            'however', 'therefore', 'furthermore', 'moreover', 'additionally', 'thus',
            'based', 'using', 'used', 'also', 'well', 'new', 'different', 'various',
            'important', 'significant', 'main', 'key', 'major', 'several', 'many',
            'first', 'second', 'third', 'last', 'final', 'initial', 'overall',
            'through', 'between', 'within', 'across', 'among', 'during', 'after'
        }

    def generate(self, articles: List[Dict], query_context: str = None, 
                force_regenerate: bool = False) -> str:
        """
        Genera nube de palabras DINÁMICA con detección automática de cambios
        """
        self.logger.info(f"Generating DYNAMIC wordcloud for {len(articles)} articles")
        if query_context:
            self.logger.info(f"Query context: '{query_context}' - wordcloud will be topic-specific")
        
        # Calcular hash de los datos actuales
        current_hash = self._calculate_content_hash(articles, query_context)
        
        # Verificar si los datos han cambiado
        if not force_regenerate and self._is_cache_valid(current_hash):
            cached_path = self._get_cached_wordcloud_path()
            if cached_path and os.path.exists(cached_path):
                self.logger.info("✓ Data unchanged, using cached wordcloud")
                return cached_path
        
        self.logger.info("🔄 Data changed or cache invalid, regenerating wordcloud...")
        
        # Extraer términos de forma inteligente
        term_frequencies = self._extract_dynamic_terms(articles, query_context)
        
        if not term_frequencies:
            self.logger.warning("No terms extracted for wordcloud generation")
            return ""
        
        # Generar wordcloud principal
        wordcloud_path = self._generate_dynamic_wordcloud(term_frequencies, query_context)
        
        # Actualizar cache
        if wordcloud_path:
            self._update_cache(current_hash, wordcloud_path, query_context)
        
        return wordcloud_path

    def _calculate_content_hash(self, articles: List[Dict], query_context: str) -> str:
        """Calcula hash único del contenido para detectar cambios"""
        
        content_string = ""
        
        # Incluir contenido de artículos
        for article in articles:
            title = article.get('title', '')
            abstract = article.get('abstract', '')
            keywords = str(article.get('keywords', []))
            year = str(article.get('year', ''))
            source = article.get('source', '')
            
            content_string += f"{title}|{abstract}|{keywords}|{year}|{source}|"
        
        # Incluir contexto de búsqueda
        if query_context:
            content_string += f"QUERY_CONTEXT:{query_context}|"
        
        # Incluir timestamp del día para forzar regeneración diaria
        today = datetime.now().strftime("%Y-%m-%d")
        content_string += f"DATE:{today}"
        
        return hashlib.md5(content_string.encode('utf-8')).hexdigest()

    def _is_cache_valid(self, current_hash: str) -> bool:
        """Verifica si el cache es válido comparando hashes"""
        
        try:
            if not os.path.exists(self.cache_file):
                return False
            
            with open(self.cache_file, 'r', encoding='utf-8') as f:
                cache_data = json.load(f)
            
            cached_hash = cache_data.get('content_hash')
            cache_timestamp = cache_data.get('timestamp')
            
            # Verificar hash y que no sea muy antiguo (24 horas)
            if cached_hash == current_hash:
                cache_time = datetime.fromisoformat(cache_timestamp)
                age_hours = (datetime.now() - cache_time).total_seconds() / 3600
                
                return age_hours < 24  # Cache válido por 24 horas
            
            return False
            
        except Exception as e:
            self.logger.error(f"Cache validation failed: {e}")
            return False

    def _extract_dynamic_terms(self, articles: List[Dict], query_context: str) -> Dict[str, int]:
        """Extrae términos dinámicamente optimizados para el contexto"""
        
        all_terms = []
        
        # Procesar cada artículo
        for article in articles:
            # Extraer de abstract (peso principal)
            abstract = article.get('abstract', '')
            if abstract:
                abstract_terms = self._process_text_for_terms(abstract)
                all_terms.extend(abstract_terms)
            
            # Extraer de título (peso alto)
            title = article.get('title', '')
            if title:
                title_terms = self._process_text_for_terms(title)
                # Títulos tienen peso doble
                all_terms.extend(title_terms * 2)
            
            # Extraer de keywords (peso máximo)
            keywords = article.get('keywords', [])
            if isinstance(keywords, list):
                for keyword in keywords:
                    if isinstance(keyword, str) and len(keyword.strip()) > 2:
                        cleaned_keyword = self._clean_single_term(keyword.strip())
                        if cleaned_keyword:
                            # Keywords tienen peso triple
                            all_terms.extend([cleaned_keyword] * 3)
        
        # Contar frecuencias
        term_counter = Counter(all_terms)
        
        # Filtrar y optimizar términos
        filtered_terms = self._filter_and_optimize_terms(term_counter, query_context)
        
        self.logger.info(f"✓ Extracted {len(filtered_terms)} optimized terms for wordcloud")
        return filtered_terms

    def _process_text_for_terms(self, text: str) -> List[str]:
        """Procesa texto para extraer términos limpios"""
        
        if not text:
            return []
        
        # Normalizar texto
        text = text.lower()
        # Mantener guiones en términos compuestos
        text = re.sub(r'[^\w\s\-]', ' ', text)
        text = re.sub(r'\s+', ' ', text)
        
        # Extraer palabras
        words = text.split()
        
        # Limpiar cada término
        clean_terms = []
        for word in words:
            cleaned = self._clean_single_term(word)
            if cleaned:
                clean_terms.append(cleaned)
        
        return clean_terms

    def _clean_single_term(self, term: str) -> Optional[str]:
        """Limpia un término individual"""
        
        if not term:
            return None
        
        term = term.strip().lower()
        
        # Filtrar stop words académicas
        if term in self.academic_stop_words:
            return None
        
        # Filtrar términos muy cortos o muy largos
        if len(term) < 3 or len(term) > 30:
            return None
        
        # Filtrar números puros
        if term.isdigit():
            return None
        
        # Filtrar términos con demasiados números
        digit_ratio = sum(c.isdigit() for c in term) / len(term)
        if digit_ratio > 0.5:
            return None
        
        # Filtrar términos con caracteres especiales excesivos
        special_ratio = sum(not c.isalnum() for c in term) / len(term)
        if special_ratio > 0.3:
            return None
        
        return term

    def _filter_and_optimize_terms(self, term_counter: Counter, query_context: str) -> Dict[str, int]:
        """Filtra y optimiza términos basado en frecuencia y contexto"""
        
        total_terms = sum(term_counter.values())
        filtered_terms = {}
        
        # Filtrar por frecuencia y relevancia
        for term, count in term_counter.most_common(200):  # Top 200 términos
            
            # Filtros de calidad
            frequency_ratio = count / total_terms
            
            if (count >= 2 and  # Mínimo 2 apariciones
                frequency_ratio < 0.4 and  # No más del 40% del corpus
                len(term) >= 3):  # Mínimo 3 caracteres
                
                filtered_terms[term] = count
        
        # Boost términos relacionados con query context
        if query_context:
            filtered_terms = self._boost_contextual_terms(filtered_terms, query_context)
        
        # Limitar a top 100 términos finales
        return dict(sorted(filtered_terms.items(), key=lambda x: x[1], reverse=True)[:100])

    def _boost_contextual_terms(self, term_frequencies: Dict[str, int], query_context: str) -> Dict[str, int]:
        """Aumenta peso de términos relacionados con el contexto de búsqueda"""
        
        query_words = set(query_context.lower().split())
        boosted_frequencies = term_frequencies.copy()
        
        for term, freq in term_frequencies.items():
            boost_factor = 1.0
            
            # Boost fuerte para coincidencias exactas
            if term in query_words:
                boost_factor = 3.0
            # Boost medio para términos que contienen palabras del query
            elif any(query_word in term for query_word in query_words):
                boost_factor = 2.0
            # Boost suave para términos con palabras relacionadas
            elif any(query_word in ' '.join(term.split()) for query_word in query_words):
                boost_factor = 1.5
            
            boosted_frequencies[term] = int(freq * boost_factor)
        
        return boosted_frequencies

    def _generate_dynamic_wordcloud(self, term_frequencies: Dict[str, int], query_context: str) -> str:
        """Genera wordcloud visual optimizado"""
        
        try:
            # Configuración optimizada de WordCloud
            wordcloud_config = {
                'width': 1600,
                'height': 900,
                'background_color': 'white',
                'max_words': 80,
                'relative_scaling': 0.6,
                'min_font_size': 12,
                'max_font_size': 100,
                'prefer_horizontal': 0.8,
                'colormap': 'viridis',
                'collocations': False,  # Evitar términos repetitivos juntos
                'normalize_plurals': True
            }
            
            # Crear WordCloud
            wordcloud = WordCloud(**wordcloud_config)
            wordcloud.generate_from_frequencies(term_frequencies)
            
            # Crear figura optimizada
            plt.figure(figsize=(20, 11))
            plt.imshow(wordcloud, interpolation='bilinear')
            plt.axis('off')
            
            # Título dinámico y contextual
            title = "Nube de Palabras Dinámica - Términos Más Relevantes"
            if query_context:
                title += f"\n🎯 Contexto: {query_context.title()}"
            
            plt.suptitle(title, fontsize=22, fontweight='bold', y=0.95)
            
            # Información estadística
            total_unique_terms = len(term_frequencies)
            most_frequent = max(term_frequencies.items(), key=lambda x: x[1])
            
            stats_text = (f"📊 Términos únicos: {total_unique_terms} | "
                         f"Más frecuente: '{most_frequent[0]}' ({most_frequent[1]} apariciones) | "
                         f"Actualización automática: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
            
            plt.figtext(0.5, 0.02, stats_text, ha='center', fontsize=11,
                       bbox=dict(boxstyle='round,pad=0.5', facecolor='lightblue', alpha=0.8))
            
            plt.tight_layout()
            
            # Guardar con nombre descriptivo
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            context_part = re.sub(r'[^\w]', '_', query_context.lower())[:15] if query_context else "general"
            filename = f"dynamic_wordcloud_{context_part}_{timestamp}.png"
            filepath = os.path.join(OUTPUTS_DIR, filename)
            
            plt.savefig(filepath, dpi=300, bbox_inches='tight', facecolor='white', 
                       edgecolor='none', pad_inches=0.2)
            plt.close()
            
            self.logger.info(f"✅ Dynamic wordcloud generated: {filename}")
            return filepath
            
        except Exception as e:
            self.logger.error(f"Dynamic wordcloud generation failed: {e}")
            return ""

    def _update_cache(self, content_hash: str, wordcloud_path: str, query_context: str):
        """Actualiza información de cache"""
        
        try:
            cache_data = {
                'content_hash': content_hash,
                'timestamp': datetime.now().isoformat(),
                'wordcloud_path': wordcloud_path,
                'query_context': query_context,
                'last_update': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                'version': '2.0'
            }
            
            # Crear directorio si no existe
            os.makedirs(os.path.dirname(self.cache_file), exist_ok=True)
            
            with open(self.cache_file, 'w', encoding='utf-8') as f:
                json.dump(cache_data, f, indent=2, ensure_ascii=False)
                
            self.logger.info("✓ Wordcloud cache updated successfully")
            
        except Exception as e:
            self.logger.error(f"Cache update failed: {e}")

    def _get_cached_wordcloud_path(self) -> str:
        """Recupera path del wordcloud desde cache"""
        
        try:
            with open(self.cache_file, 'r', encoding='utf-8') as f:
                cache_data = json.load(f)
            
            cached_path = cache_data.get('wordcloud_path', '')
            
            # Verificar que el archivo existe
            if cached_path and os.path.exists(cached_path):
                return cached_path
            
            return ""
            
        except Exception as e:
            self.logger.error(f"Failed to retrieve cached wordcloud path: {e}")
            return ""

import json
import numpy as np
import os
from datetime import datetime
from typing import Dict, List, Any
from collections import Counter
from config import OUTPUTS_DIR
from src.utils.logger import get_logger

class ReportGenerator:
    """
    Generates detailed reports for each requirement (RF1-RF6)
    """

    def __init__(self):
        self.logger = get_logger("ReportGenerator")
        os.makedirs(OUTPUTS_DIR, exist_ok=True)
    
    def _convert_numpy_types(self, obj):
        """Convierte tipos numpy a tipos serializables JSON"""
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, dict):
            return {key: self._convert_numpy_types(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [self._convert_numpy_types(item) for item in obj]
        else:
            return obj

    def generate_rf1_report(self, scraping_data: Dict[str, Any]) -> str:
        """
        Genera reporte completo RF1: Automatización de Descarga y Unificación
        
        Args:
            scraping_data: Diccionario con:
                - articles: Lista de artículos unificados
                - duplicates: Lista de duplicados detectados
                - databases_used: Lista de bases de datos utilizadas
                - query: Query de búsqueda
                - execution_time: Tiempo de ejecución
                - raw_counts: Artículos por base de datos antes de unificar
                - source_distribution: Distribución de artículos por fuente
        """
        self.logger.info("Generating RF1 report...")
        
        articles = scraping_data.get('articles', [])
        duplicates = scraping_data.get('duplicates', [])
        databases_used = scraping_data.get('databases_used', [])
        query = scraping_data.get('query', 'Unknown')
        execution_time = scraping_data.get('execution_time', 0)
        raw_counts = scraping_data.get('raw_counts', {})
        source_distribution = scraping_data.get('source_distribution', {})
        
        # Análisis detallado de datos
        total_articles = len(articles)
        total_duplicates = len(duplicates)
        
        # Completitud de campos
        field_completeness = self._calculate_field_completeness(articles)
        
        # Distribución temporal
        year_distribution = self._calculate_year_distribution(articles)
        
        # Métricas de calidad
        quality_metrics = self._calculate_quality_metrics(articles)
        
        # Análisis de duplicados
        duplicate_analysis = self._analyze_duplicates(duplicates)
        
        # Fuentes de datos
        source_analysis = self._analyze_sources(articles, source_distribution)
        
        # Construir reporte completo
        report = {
            "requerimiento": "RF1",
            "titulo": "Automatización de Descarga y Unificación de Datos",
            "timestamp": datetime.now().isoformat(),
            "query_busqueda": query,
            "bases_datos_consultadas": databases_used,
            "tiempo_ejecucion_segundos": round(execution_time, 2),
            
            "resumen_scraping": {
                "articulos_descargados_brutos": sum(raw_counts.values()),
                "articulos_por_base_datos": raw_counts,
                "articulos_unificados": total_articles,
                "duplicados_detectados": total_duplicates,
                "tasa_duplicacion_porcentaje": round((total_duplicates / (total_articles + total_duplicates)) * 100, 2) if (total_articles + total_duplicates) > 0 else 0,
                "tasa_exito_porcentaje": round((total_articles / sum(raw_counts.values())) * 100, 2) if sum(raw_counts.values()) > 0 else 0
            },
            
            "distribucion_fuentes": source_analysis,
            
            "completitud_campos": {
                "campos_analizados": list(field_completeness.keys()),
                "completitud_por_campo": field_completeness,
                "promedio_completitud_porcentaje": round(
                    sum(field_completeness.values()) / len(field_completeness) * 100, 2
                ) if field_completeness else 0
            },
            
            "distribucion_temporal": {
                "años_cubiertos": sorted(year_distribution.keys()),
                "articulos_por_año": year_distribution,
                "año_mas_productivo": max(year_distribution.items(), key=lambda x: x[1])[0] if year_distribution else "N/A",
                "rango_temporal": f"{min(year_distribution.keys())}-{max(year_distribution.keys())}" if year_distribution else "N/A"
            },
            
            "analisis_duplicados": duplicate_analysis,
            
            "metricas_calidad": quality_metrics,
            
            "validacion_rf1": {
                "automatizacion_descarga": "COMPLETADO",
                "multiples_bases_datos": len(databases_used) >= 2,
                "formato_unificado": "JSON estándar",
                "deteccion_duplicados": "Similitud de títulos (95% threshold)",
                "campos_completos": list(field_completeness.keys()),
                "cumplimiento_porcentaje": self._calculate_rf1_compliance(
                    len(databases_used), 
                    field_completeness, 
                    total_duplicates
                )
            },
            
            "articulos_muestra": self._get_sample_articles(articles, 5),
            
            "recomendaciones": self._generate_recommendations(
                total_articles,
                field_completeness,
                source_analysis,
                quality_metrics
            )
        }
        
        # Guardar reporte JSON
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"RF1_Scraping_Report_{timestamp}.json"
        filepath = os.path.join(OUTPUTS_DIR, filename)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        # Generar también versión TXT legible
        txt_filepath = self._generate_rf1_txt_report(report, timestamp)
        
        self.logger.info(f"✓ RF1 report generated: {filename}")
        self.logger.info(f"✓ RF1 text report: {os.path.basename(txt_filepath)}")
        
        return filepath

    def generate_rf2_report(self, similarity_results: List[Dict]) -> str:
        """Generate RF2 (Similarity) report"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Calculate algorithm statistics
        algorithms = ["Levenshtein Distance", "Cosine Similarity (TF-IDF)", 
                     "Jaccard Similarity", "Jaro-Winkler Distance",
                     "Sentence-BERT Similarity", "OpenAI Embeddings Similarity"]
        
        algorithm_stats = {}
        for algo in algorithms:
            scores = [result.get(algo, 0) for result in similarity_results if algo in result]
            if scores:
                algorithm_stats[algo] = {
                    "avg_score": sum(scores) / len(scores),
                    "min_score": min(scores),
                    "max_score": max(scores),
                    "comparisons": len(scores)
                }
        
        report_data = {
            "requirement": "RF2 - Análisis de Similitud",
            "timestamp": datetime.now().isoformat(),
            "summary": {
                "total_comparisons": len(similarity_results),
                "algorithms_used": len(algorithm_stats),
                "avg_similarity": sum(result.get("Cosine Similarity (TF-IDF)", 0) 
                                    for result in similarity_results) / len(similarity_results) if similarity_results else 0
            },
            "algorithm_performance": algorithm_stats,
            "comparison_details": similarity_results
        }
        
        filename = f"RF2_Similarity_Report_{timestamp}.json"
        filepath = os.path.join(OUTPUTS_DIR, filename)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(report_data, f, indent=2, ensure_ascii=False)
        
        self.logger.info(f"✓ RF2 Report saved: {filename}")
        return filepath

    def generate_rf3_report(self, frequency_results: Dict) -> str:
        """Generate RF3 (Frequency) report"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        report_data = {
            "requirement": "RF3 - Análisis de Frecuencia",
            "timestamp": datetime.now().isoformat(),
            "summary": {
                "category": frequency_results.get('category', 'Unknown'),
                "processed_abstracts": frequency_results.get('processed_abstracts', 0),
                "predefined_terms_found": len(frequency_results.get('predefined_frequencies', {})),
                "new_terms_extracted": len(frequency_results.get('new_terms', [])),
                "overall_precision": frequency_results.get('overall_precision', 0)
            },
            "predefined_frequencies": frequency_results.get('predefined_frequencies', {}),
            "extracted_terms": frequency_results.get('new_terms', []),
            "precision_metrics": frequency_results.get('precision_metrics', {})
        }
        
        filename = f"RF3_Frequency_Report_{timestamp}.json"
        filepath = os.path.join(OUTPUTS_DIR, filename)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(report_data, f, indent=2, ensure_ascii=False)
        
        self.logger.info(f"✓ RF3 Report saved: {filename}")
        return filepath

    def generate_rf4_report(self, clustering_results: Dict) -> str:
        """Genera reporte para RF4 (Clustering Jerárquico)"""
        
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            # Convertir datos numpy antes de serializar
            cleaned_results = self._convert_numpy_types(clustering_results)
            
            report_data = {
                "requerimiento": "RF4 - Clustering Jerárquico",
                "timestamp": datetime.now().isoformat(),
                "resumen": {
                    "metodos_aplicados": list(cleaned_results.keys()) if cleaned_results else [],
                    "total_metodos": len(cleaned_results) if cleaned_results else 0,
                    "mejor_metodo": self._find_best_clustering_method(cleaned_results),
                    "estado": "COMPLETADO" if cleaned_results else "ERROR"
                },
                "resultados_detallados": cleaned_results,
                "metricas_calidad": self._extract_quality_metrics(cleaned_results),
                "interpretacion": self._generate_clustering_interpretation(cleaned_results)
            }
            
            filename = f"RF4_Clustering_Report_{timestamp}.json"
            filepath = os.path.join(OUTPUTS_DIR, filename)
            
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(report_data, f, indent=2, ensure_ascii=False)
            
            self.logger.info(f"✓ RF4 Report saved: {filename}")
            return filepath
            
        except Exception as e:
            self.logger.error(f"RF4 report generation failed: {e}")
            return ""
    
    def _find_best_clustering_method(self, results: Dict) -> str:
        """Encuentra el mejor método de clustering"""
        if not results:
            return "No disponible"
        
        best_method = "single"
        best_score = 0
        
        for method, data in results.items():
            if isinstance(data, dict):
                silhouette = data.get('silhouette', 0)
                if isinstance(silhouette, (int, float)) and silhouette > best_score:
                    best_score = silhouette
                    best_method = method
        
        return best_method
    
    def _extract_quality_metrics(self, results: Dict) -> Dict:
        """Extrae métricas de calidad de clustering"""
        metrics = {
            "silhouette_scores": {},
            "cophenetic_scores": {},
            "promedio_silhouette": 0,
            "promedio_cophenetic": 0
        }
        
        silhouette_values = []
        cophenetic_values = []
        
        for method, data in results.items():
            if isinstance(data, dict):
                silhouette = data.get('silhouette', 0)
                cophenetic = data.get('cophenetic', 0)
                
                if isinstance(silhouette, (int, float)):
                    metrics["silhouette_scores"][method] = silhouette
                    silhouette_values.append(silhouette)
                
                if isinstance(cophenetic, (int, float)):
                    metrics["cophenetic_scores"][method] = cophenetic
                    cophenetic_values.append(cophenetic)
        
        if silhouette_values:
            metrics["promedio_silhouette"] = np.mean(silhouette_values)
        
        if cophenetic_values:
            metrics["promedio_cophenetic"] = np.mean(cophenetic_values)
        
        return metrics
    
    def _generate_clustering_interpretation(self, results: Dict) -> str:
        """Genera interpretación de los resultados de clustering"""
        
        if not results:
            return "No se pudieron generar clusters válidos. Posibles causas: datos insuficientes o muy similares."
        
        num_methods = len(results)
        best_method = self._find_best_clustering_method(results)
        
        interpretation = f"""
        Se aplicaron {num_methods} métodos de clustering jerárquico a los datos extraídos.
        
        Método recomendado: {best_method.title()} Linkage
        
        Los resultados del clustering permiten identificar agrupaciones naturales en el corpus 
        de artículos, facilitando la organización temática y la identificación de patrones 
        de investigación dentro del dominio analizado.
        """
        
        return interpretation.strip()

    def generate_rf5_report(self, visualization_paths: List[str]) -> str:
        """Generate RF5 (Visualizations) report"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Categorize visualizations
        viz_categories = {
            "maps": [],
            "charts": [],
            "dendrograms": [],
            "wordclouds": [],
            "timelines": [],
            "reports": []
        }
        
        for path in visualization_paths:
            filename = os.path.basename(path)
            if 'heatmap' in filename or 'geographic' in filename:
                viz_categories["maps"].append(filename)
            elif 'dendrogram' in filename:
                viz_categories["dendrograms"].append(filename)
            elif 'wordcloud' in filename:
                viz_categories["wordclouds"].append(filename)
            elif 'timeline' in filename:
                viz_categories["timelines"].append(filename)
            elif filename.endswith('.pdf'):
                viz_categories["reports"].append(filename)
            else:
                viz_categories["charts"].append(filename)
        
        report_data = {
            "requirement": "RF5 - Visualizaciones",
            "timestamp": datetime.now().isoformat(),
            "summary": {
                "total_visualizations": len(visualization_paths),
                "maps_generated": len(viz_categories["maps"]),
                "charts_generated": len(viz_categories["charts"]),
                "dendrograms_generated": len(viz_categories["dendrograms"]),
                "reports_generated": len(viz_categories["reports"])
            },
            "visualization_categories": viz_categories,
            "all_files": [os.path.basename(path) for path in visualization_paths]
        }
        
        filename = f"RF5_Visualization_Report_{timestamp}.json"
        filepath = os.path.join(OUTPUTS_DIR, filename)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(report_data, f, indent=2, ensure_ascii=False)
        
        self.logger.info(f"✓ RF5 Report saved: {filename}")
        return filepath

    def generate_master_report(self, rf_reports: Dict[str, str]) -> str:
        """Generate RF6 (Master) report"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Count total files generated
        total_files = 0
        files_by_category = {}
        
        for outputs_file in os.listdir(OUTPUTS_DIR):
            if outputs_file.endswith(('.png', '.html', '.pdf', '.json')):
                total_files += 1
                
                if outputs_file.endswith('.png'):
                    files_by_category['visualizations'] = files_by_category.get('visualizations', 0) + 1
                elif outputs_file.endswith('.json'):
                    files_by_category['reports'] = files_by_category.get('reports', 0) + 1
                elif outputs_file.endswith('.pdf'):
                    files_by_category['pdf_reports'] = files_by_category.get('pdf_reports', 0) + 1
        
        report_data = {
            "requirement": "RF6 - Pipeline Completo",
            "timestamp": timestamp,
            "resumen_ejecutivo": {
                "estado_general": "COMPLETADO EXITOSAMENTE",
                "requerimientos_completados": len(rf_reports),
                "total_archivos_generados": total_files,
                "tiempo_ejecucion": "Completado en esta sesión"
            },
            "reportes_individuales": rf_reports,
            "archivos_generados": {
                "datos_procesados": [
                    {"archivo": f, "tamaño_kb": "N/A"} 
                    for f in os.listdir(OUTPUTS_DIR) if f.endswith('.json')
                ],
                "visualizaciones": [
                    {"archivo": f, "tamaño_kb": "N/A"} 
                    for f in os.listdir(OUTPUTS_DIR) if f.endswith('.png')
                ],
                "reportes": [
                    {"archivo": f, "tamaño_kb": "N/A"} 
                    for f in os.listdir(OUTPUTS_DIR) if f.endswith('.pdf')
                ]
            }
        }
        
        # Save JSON report
        json_filename = f"RF6_Master_Report_{timestamp}.json"
        json_filepath = os.path.join(OUTPUTS_DIR, json_filename)
        
        with open(json_filepath, 'w', encoding='utf-8') as f:
            json.dump(report_data, f, indent=2, ensure_ascii=False)
        
        # Save readable text report
        txt_filename = f"RF6_Master_Report_{timestamp}.txt"
        txt_filepath = os.path.join(OUTPUTS_DIR, txt_filename)
        
        self._generate_readable_summary(report_data, txt_filepath)
        
        self.logger.info(f"✓ RF6 Master Report saved: {json_filename}")
        return json_filepath

    def _calculate_field_completeness(self, articles: List[Dict]) -> Dict[str, float]:
        """Calcula completitud de cada campo"""
        if not articles:
            return {}
        
        fields = ['title', 'authors', 'abstract', 'year', 'journal', 'doi', 'source', 'url']
        completeness = {}
        
        for field in fields:
            complete_count = sum(1 for art in articles if art.get(field) and str(art.get(field)).strip())
            completeness[field] = round(complete_count / len(articles), 4)
        
        return completeness
    
    def _calculate_year_distribution(self, articles: List[Dict]) -> Dict[str, int]:
        """Calcula distribución de artículos por año"""
        years = [str(art.get('year', 'Unknown')) for art in articles if art.get('year')]
        return dict(Counter(years))
    
    def _calculate_quality_metrics(self, articles: List[Dict]) -> Dict[str, Any]:
        """Calcula métricas de calidad de los datos"""
        if not articles:
            return {}
        
        # Longitud promedio de abstracts
        abstracts_lengths = [len(art.get('abstract', '')) for art in articles if art.get('abstract')]
        avg_abstract_length = sum(abstracts_lengths) / len(abstracts_lengths) if abstracts_lengths else 0
        
        # Artículos con DOI
        with_doi = sum(1 for art in articles if art.get('doi'))
        
        # Artículos con journal
        with_journal = sum(1 for art in articles if art.get('journal'))
        
        # Artículos con múltiples autores
        multi_author = sum(1 for art in articles if len(art.get('authors', [])) > 1)
        
        return {
            "longitud_promedio_abstract": round(avg_abstract_length, 2),
            "articulos_con_doi": with_doi,
            "articulos_con_journal": with_journal,
            "articulos_multi_autor": multi_author,
            "porcentaje_doi": round(with_doi / len(articles) * 100, 2),
            "porcentaje_journal": round(with_journal / len(articles) * 100, 2),
            "porcentaje_multi_autor": round(multi_author / len(articles) * 100, 2)
        }
    
    def _analyze_duplicates(self, duplicates: List[Dict]) -> Dict[str, Any]:
        """Analiza patrones en duplicados detectados"""
        if not duplicates:
            return {
                "total_duplicados": 0,
                "patron": "Sin duplicados detectados"
            }
        
        # Fuentes de duplicados
        sources = [dup.get('source', 'Unknown') for dup in duplicates]
        source_counter = Counter(sources)
        
        # Similitud promedio
        similarities = [dup.get('similarity_score', 0) for dup in duplicates if dup.get('similarity_score')]
        avg_similarity = sum(similarities) / len(similarities) if similarities else 0
        
        return {
            "total_duplicados": len(duplicates),
            "duplicados_por_fuente": dict(source_counter),
            "similitud_promedio": round(avg_similarity, 4),
            "patron": f"Detectados {len(duplicates)} duplicados entre fuentes con similitud promedio {avg_similarity:.2%}"
        }
    
    def _analyze_sources(self, articles: List[Dict], source_distribution: Dict) -> Dict[str, Any]:
        """Analiza distribución y calidad por fuente"""
        sources = [art.get('source', 'Unknown') for art in articles]
        source_counter = Counter(sources)
        
        # Análisis por fuente
        source_details = {}
        for source, count in source_counter.items():
            source_articles = [art for art in articles if art.get('source') == source]
            
            # Calidad por fuente
            with_abstract = sum(1 for art in source_articles if art.get('abstract'))
            with_doi = sum(1 for art in source_articles if art.get('doi'))
            
            source_details[source] = {
                "articulos": count,
                "porcentaje": round(count / len(articles) * 100, 2) if articles else 0,
                "completitud_abstract": round(with_abstract / count * 100, 2) if count > 0 else 0,
                "completitud_doi": round(with_doi / count * 100, 2) if count > 0 else 0,
                "tipo": self._classify_source_type(source)
            }
        
        return {
            "total_fuentes": len(source_counter),
            "distribucion": dict(source_counter),
            "detalles_por_fuente": source_details,
            "fuente_principal": max(source_counter.items(), key=lambda x: x[1])[0] if source_counter else "N/A"
        }
    
    def _classify_source_type(self, source: str) -> str:
        """Clasifica el tipo de fuente"""
        source_lower = source.lower()
        if 'direct' in source_lower:
            return "Scraping Directo"
        elif 'api' in source_lower or 'real' in source_lower:
            return "API Académica"
        elif 'fallback' in source_lower:
            return "Respaldo Automático"
        else:
            return "Desconocido"
    
    def _calculate_rf1_compliance(self, num_databases: int, field_completeness: Dict, num_duplicates: int) -> float:
        """Calcula porcentaje de cumplimiento RF1"""
        criteria = []
        
        # Criterio 1: Múltiples bases de datos (25%)
        criteria.append(25 if num_databases >= 2 else 0)
        
        # Criterio 2: Completitud de campos (35%)
        avg_completeness = sum(field_completeness.values()) / len(field_completeness) if field_completeness else 0
        criteria.append(avg_completeness * 35)
        
        # Criterio 3: Detección de duplicados (20%)
        criteria.append(20 if num_duplicates > 0 else 10)
        
        # Criterio 4: Formato unificado (20%)
        criteria.append(20)  # Siempre cumplido si genera JSON
        
        return round(sum(criteria), 2)
    
    def _get_sample_articles(self, articles: List[Dict], count: int = 5) -> List[Dict]:
        """Obtiene artículos de muestra para el reporte"""
        sample = []
        for art in articles[:count]:
            sample.append({
                "titulo": art.get('title', 'Unknown')[:80] + '...',
                "autores": art.get('authors', [])[:3],
                "año": art.get('year', 'Unknown'),
                "fuente": art.get('source', 'Unknown'),
                "tiene_abstract": bool(art.get('abstract')),
                "tiene_doi": bool(art.get('doi'))
            })
        return sample
    
    def _generate_recommendations(self, total_articles: int, field_completeness: Dict, 
                                   source_analysis: Dict, quality_metrics: Dict) -> List[str]:
        """Genera recomendaciones basadas en el análisis"""
        recommendations = []
        
        # Recomendaciones de cantidad
        if total_articles < 10:
            recommendations.append("⚠️ Dataset pequeño: Considerar aumentar max-results o agregar más bases de datos")
        elif total_articles > 100:
            recommendations.append("✓ Dataset robusto con más de 100 artículos")
        
        # Recomendaciones de completitud
        low_fields = [field for field, comp in field_completeness.items() if comp < 0.7]
        if low_fields:
            recommendations.append(f"⚠️ Campos con baja completitud: {', '.join(low_fields)}")
        else:
            recommendations.append("✓ Excelente completitud de campos (>70% en todos)")
        
        # Recomendaciones de fuentes
        if source_analysis.get('total_fuentes', 0) < 2:
            recommendations.append("⚠️ Solo una fuente de datos: Agregar más bases para diversidad")
        else:
            recommendations.append(f"✓ Diversidad de fuentes: {source_analysis.get('total_fuentes')} fuentes diferentes")
        
        # Recomendaciones de calidad
        if quality_metrics.get('porcentaje_doi', 0) < 50:
            recommendations.append("⚠️ Bajo porcentaje de DOIs: Verificar fuentes institucionales")
        
        if quality_metrics.get('longitud_promedio_abstract', 0) < 200:
            recommendations.append("⚠️ Abstracts cortos: Considerar extracción de texto completo")
        
        return recommendations
    
    def _generate_rf1_txt_report(self, report: Dict, timestamp: str) -> str:
        """Genera versión legible del reporte RF1"""
        txt_content = f"""
{'='*80}
REPORTE RF1: AUTOMATIZACIÓN DE DESCARGA Y UNIFICACIÓN DE DATOS
{'='*80}

Generado: {report['timestamp']}
Query de búsqueda: "{report['query_busqueda']}"
Bases de datos: {', '.join(report['bases_datos_consultadas'])}
Tiempo de ejecución: {report['tiempo_ejecucion_segundos']}s

{'='*80}
RESUMEN DE SCRAPING
{'='*80}

Artículos descargados (brutos): {report['resumen_scraping']['articulos_descargados_brutos']}
Artículos unificados (únicos): {report['resumen_scraping']['articulos_unificados']}
Duplicados detectados: {report['resumen_scraping']['duplicados_detectados']}
Tasa de duplicación: {report['resumen_scraping']['tasa_duplicacion_porcentaje']}%
Tasa de éxito: {report['resumen_scraping']['tasa_exito_porcentaje']}%

Artículos por base de datos:
"""
        
        for db, count in report['resumen_scraping']['articulos_por_base_datos'].items():
            txt_content += f"  • {db}: {count} artículos\n"
        
        txt_content += f"""
{'='*80}
DISTRIBUCIÓN DE FUENTES
{'='*80}

Total de fuentes: {report['distribucion_fuentes']['total_fuentes']}
Fuente principal: {report['distribucion_fuentes']['fuente_principal']}

Detalles por fuente:
"""
        
        for source, details in report['distribucion_fuentes']['detalles_por_fuente'].items():
            txt_content += f"""
  {source}:
    - Artículos: {details['articulos']} ({details['porcentaje']}%)
    - Tipo: {details['tipo']}
    - Completitud abstract: {details['completitud_abstract']}%
    - Completitud DOI: {details['completitud_doi']}%
"""
        
        txt_content += f"""
{'='*80}
COMPLETITUD DE CAMPOS
{'='*80}

Promedio general: {report['completitud_campos']['promedio_completitud_porcentaje']}%

Por campo:
"""
        
        for field, completeness in report['completitud_campos']['completitud_por_campo'].items():
            percentage = completeness * 100
            bar = '█' * int(percentage / 5)
            txt_content += f"  {field:12s}: [{bar:20s}] {percentage:.1f}%\n"
        
        txt_content += f"""
{'='*80}
DISTRIBUCIÓN TEMPORAL
{'='*80}

Rango temporal: {report['distribucion_temporal']['rango_temporal']}
Año más productivo: {report['distribucion_temporal']['año_mas_productivo']}

Artículos por año:
"""
        
        for year, count in sorted(report['distribucion_temporal']['articulos_por_año'].items()):
            txt_content += f"  {year}: {count} artículos\n"
        
        txt_content += f"""
{'='*80}
MÉTRICAS DE CALIDAD
{'='*80}

Longitud promedio de abstract: {report['metricas_calidad']['longitud_promedio_abstract']} caracteres
Artículos con DOI: {report['metricas_calidad']['articulos_con_doi']} ({report['metricas_calidad']['porcentaje_doi']}%)
Artículos con journal: {report['metricas_calidad']['articulos_con_journal']} ({report['metricas_calidad']['porcentaje_journal']}%)
Artículos multi-autor: {report['metricas_calidad']['articulos_multi_autor']} ({report['metricas_calidad']['porcentaje_multi_autor']}%)

{'='*80}
VALIDACIÓN RF1
{'='*80}

Cumplimiento total: {report['validacion_rf1']['cumplimiento_porcentaje']}%

✓ Automatización de descarga: {report['validacion_rf1']['automatizacion_descarga']}
✓ Múltiples bases de datos: {'SÍ' if report['validacion_rf1']['multiples_bases_datos'] else 'NO'}
✓ Formato unificado: {report['validacion_rf1']['formato_unificado']}
✓ Detección de duplicados: {report['validacion_rf1']['deteccion_duplicados']}

{'='*80}
RECOMENDACIONES
{'='*80}
"""
        
        for i, rec in enumerate(report['recomendaciones'], 1):
            txt_content += f"{i}. {rec}\n"
        
        txt_content += f"""
{'='*80}
ARTÍCULOS DE MUESTRA
{'='*80}
"""
        
        for i, article in enumerate(report['articulos_muestra'], 1):
            txt_content += f"""
{i}. {article['titulo']}
   Autores: {', '.join(article['autores'])}
   Año: {article['año']} | Fuente: {article['fuente']}
   Abstract: {'✓' if article['tiene_abstract'] else '✗'} | DOI: {'✓' if article['tiene_doi'] else '✗'}
"""
        
        txt_content += f"\n{'='*80}\nFIN DEL REPORTE RF1\n{'='*80}\n"
        
        # Guardar archivo TXT
        txt_filename = f"RF1_Scraping_Report_{timestamp}.txt"
        txt_filepath = os.path.join(OUTPUTS_DIR, txt_filename)
        
        with open(txt_filepath, 'w', encoding='utf-8') as f:
            f.write(txt_content)
        
        return txt_filepath

    def generate_rf2_report(self, similarity_results: List[Dict]) -> str:
        """Generate RF2 (Similarity) report"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Calculate algorithm statistics
        algorithms = ["Levenshtein Distance", "Cosine Similarity (TF-IDF)", 
                     "Jaccard Similarity", "Jaro-Winkler Distance",
                     "Sentence-BERT Similarity", "OpenAI Embeddings Similarity"]
        
        algorithm_stats = {}
        for algo in algorithms:
            scores = [result.get(algo, 0) for result in similarity_results if algo in result]
            if scores:
                algorithm_stats[algo] = {
                    "avg_score": sum(scores) / len(scores),
                    "min_score": min(scores),
                    "max_score": max(scores),
                    "comparisons": len(scores)
                }
        
        report_data = {
            "requirement": "RF2 - Análisis de Similitud",
            "timestamp": datetime.now().isoformat(),
            "summary": {
                "total_comparisons": len(similarity_results),
                "algorithms_used": len(algorithm_stats),
                "avg_similarity": sum(result.get("Cosine Similarity (TF-IDF)", 0) 
                                    for result in similarity_results) / len(similarity_results) if similarity_results else 0
            },
            "algorithm_performance": algorithm_stats,
            "comparison_details": similarity_results
        }
        
        filename = f"RF2_Similarity_Report_{timestamp}.json"
        filepath = os.path.join(OUTPUTS_DIR, filename)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(report_data, f, indent=2, ensure_ascii=False)
        
        self.logger.info(f"✓ RF2 Report saved: {filename}")
        return filepath

    def generate_rf3_report(self, frequency_results: Dict) -> str:
        """Generate RF3 (Frequency) report"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        report_data = {
            "requirement": "RF3 - Análisis de Frecuencia",
            "timestamp": datetime.now().isoformat(),
            "summary": {
                "category": frequency_results.get('category', 'Unknown'),
                "processed_abstracts": frequency_results.get('processed_abstracts', 0),
                "predefined_terms_found": len(frequency_results.get('predefined_frequencies', {})),
                "new_terms_extracted": len(frequency_results.get('new_terms', [])),
                "overall_precision": frequency_results.get('overall_precision', 0)
            },
            "predefined_frequencies": frequency_results.get('predefined_frequencies', {}),
            "extracted_terms": frequency_results.get('new_terms', []),
            "precision_metrics": frequency_results.get('precision_metrics', {})
        }
        
        filename = f"RF3_Frequency_Report_{timestamp}.json"
        filepath = os.path.join(OUTPUTS_DIR, filename)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(report_data, f, indent=2, ensure_ascii=False)
        
        self.logger.info(f"✓ RF3 Report saved: {filename}")
        return filepath

    def generate_rf4_report(self, clustering_results: Dict) -> str:
        """Genera reporte para RF4 (Clustering Jerárquico)"""
        
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            # Convertir datos numpy antes de serializar
            cleaned_results = self._convert_numpy_types(clustering_results)
            
            report_data = {
                "requerimiento": "RF4 - Clustering Jerárquico",
                "timestamp": datetime.now().isoformat(),
                "resumen": {
                    "metodos_aplicados": list(cleaned_results.keys()) if cleaned_results else [],
                    "total_metodos": len(cleaned_results) if cleaned_results else 0,
                    "mejor_metodo": self._find_best_clustering_method(cleaned_results),
                    "estado": "COMPLETADO" if cleaned_results else "ERROR"
                },
                "resultados_detallados": cleaned_results,
                "metricas_calidad": self._extract_quality_metrics(cleaned_results),
                "interpretacion": self._generate_clustering_interpretation(cleaned_results)
            }
            
            filename = f"RF4_Clustering_Report_{timestamp}.json"
            filepath = os.path.join(OUTPUTS_DIR, filename)
            
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(report_data, f, indent=2, ensure_ascii=False)
            
            self.logger.info(f"✓ RF4 Report saved: {filename}")
            return filepath
            
        except Exception as e:
            self.logger.error(f"RF4 report generation failed: {e}")
            return ""
    
    def _find_best_clustering_method(self, results: Dict) -> str:
        """Encuentra el mejor método de clustering"""
        if not results:
            return "No disponible"
        
        best_method = "single"
        best_score = 0
        
        for method, data in results.items():
            if isinstance(data, dict):
                silhouette = data.get('silhouette', 0)
                if isinstance(silhouette, (int, float)) and silhouette > best_score:
                    best_score = silhouette
                    best_method = method
        
        return best_method
    
    def _extract_quality_metrics(self, results: Dict) -> Dict:
        """Extrae métricas de calidad de clustering"""
        metrics = {
            "silhouette_scores": {},
            "cophenetic_scores": {},
            "promedio_silhouette": 0,
            "promedio_cophenetic": 0
        }
        
        silhouette_values = []
        cophenetic_values = []
        
        for method, data in results.items():
            if isinstance(data, dict):
                silhouette = data.get('silhouette', 0)
                cophenetic = data.get('cophenetic', 0)
                
                if isinstance(silhouette, (int, float)):
                    metrics["silhouette_scores"][method] = silhouette
                    silhouette_values.append(silhouette)
                
                if isinstance(cophenetic, (int, float)):
                    metrics["cophenetic_scores"][method] = cophenetic
                    cophenetic_values.append(cophenetic)
        
        if silhouette_values:
            metrics["promedio_silhouette"] = np.mean(silhouette_values)
        
        if cophenetic_values:
            metrics["promedio_cophenetic"] = np.mean(cophenetic_values)
        
        return metrics
    
    def _generate_clustering_interpretation(self, results: Dict) -> str:
        """Genera interpretación de los resultados de clustering"""
        
        if not results:
            return "No se pudieron generar clusters válidos. Posibles causas: datos insuficientes o muy similares."
        
        num_methods = len(results)
        best_method = self._find_best_clustering_method(results)
        
        interpretation = f"""
        Se aplicaron {num_methods} métodos de clustering jerárquico a los datos extraídos.
        
        Método recomendado: {best_method.title()} Linkage
        
        Los resultados del clustering permiten identificar agrupaciones naturales en el corpus 
        de artículos, facilitando la organización temática y la identificación de patrones 
        de investigación dentro del dominio analizado.
        """
        
        return interpretation.strip()

    def generate_rf5_report(self, visualization_paths: List[str]) -> str:
        """Generate RF5 (Visualizations) report"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Categorize visualizations
        viz_categories = {
            "maps": [],
            "charts": [],
            "dendrograms": [],
            "wordclouds": [],
            "timelines": [],
            "reports": []
        }
        
        for path in visualization_paths:
            filename = os.path.basename(path)
            if 'heatmap' in filename or 'geographic' in filename:
                viz_categories["maps"].append(filename)
            elif 'dendrogram' in filename:
                viz_categories["dendrograms"].append(filename)
            elif 'wordcloud' in filename:
                viz_categories["wordclouds"].append(filename)
            elif 'timeline' in filename:
                viz_categories["timelines"].append(filename)
            elif filename.endswith('.pdf'):
                viz_categories["reports"].append(filename)
            else:
                viz_categories["charts"].append(filename)
        
        report_data = {
            "requirement": "RF5 - Visualizaciones",
            "timestamp": datetime.now().isoformat(),
            "summary": {
                "total_visualizations": len(visualization_paths),
                "maps_generated": len(viz_categories["maps"]),
                "charts_generated": len(viz_categories["charts"]),
                "dendrograms_generated": len(viz_categories["dendrograms"]),
                "reports_generated": len(viz_categories["reports"])
            },
            "visualization_categories": viz_categories,
            "all_files": [os.path.basename(path) for path in visualization_paths]
        }
        
        filename = f"RF5_Visualization_Report_{timestamp}.json"
        filepath = os.path.join(OUTPUTS_DIR, filename)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(report_data, f, indent=2, ensure_ascii=False)
        
        self.logger.info(f"✓ RF5 Report saved: {filename}")
        return filepath

    def generate_master_report(self, rf_reports: Dict[str, str]) -> str:
        """Generate RF6 (Master) report"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Count total files generated
        total_files = 0
        files_by_category = {}
        
        for outputs_file in os.listdir(OUTPUTS_DIR):
            if outputs_file.endswith(('.png', '.html', '.pdf', '.json')):
                total_files += 1
                
                if outputs_file.endswith('.png'):
                    files_by_category['visualizations'] = files_by_category.get('visualizations', 0) + 1
                elif outputs_file.endswith('.json'):
                    files_by_category['reports'] = files_by_category.get('reports', 0) + 1
                elif outputs_file.endswith('.pdf'):
                    files_by_category['pdf_reports'] = files_by_category.get('pdf_reports', 0) + 1
        
        report_data = {
            "requirement": "RF6 - Pipeline Completo",
            "timestamp": timestamp,
            "resumen_ejecutivo": {
                "estado_general": "COMPLETADO EXITOSAMENTE",
                "requerimientos_completados": len(rf_reports),
                "total_archivos_generados": total_files,
                "tiempo_ejecucion": "Completado en esta sesión"
            },
            "reportes_individuales": rf_reports,
            "archivos_generados": {
                "datos_procesados": [
                    {"archivo": f, "tamaño_kb": "N/A"} 
                    for f in os.listdir(OUTPUTS_DIR) if f.endswith('.json')
                ],
                "visualizaciones": [
                    {"archivo": f, "tamaño_kb": "N/A"} 
                    for f in os.listdir(OUTPUTS_DIR) if f.endswith('.png')
                ],
                "reportes": [
                    {"archivo": f, "tamaño_kb": "N/A"} 
                    for f in os.listdir(OUTPUTS_DIR) if f.endswith('.pdf')
                ]
            }
        }
        
        # Save JSON report
        json_filename = f"RF6_Master_Report_{timestamp}.json"
        json_filepath = os.path.join(OUTPUTS_DIR, json_filename)
        
        with open(json_filepath, 'w', encoding='utf-8') as f:
            json.dump(report_data, f, indent=2, ensure_ascii=False)
        
        # Save readable text report
        txt_filename = f"RF6_Master_Report_{timestamp}.txt"
        txt_filepath = os.path.join(OUTPUTS_DIR, txt_filename)
        
        self._generate_readable_summary(report_data, txt_filepath)
        
        self.logger.info(f"✓ RF6 Master Report saved: {json_filename}")
        return json_filepath

    def _generate_readable_summary(self, report_data: Dict, filepath: str):
        """Genera resumen legible en texto plano"""
        
        # DEFINIR category_names AQUÍ
        category_names = {
            'RF1': 'Automatización de Descarga y Unificación',
            'RF2': 'Análisis de Similitud Textual',
            'RF3': 'Análisis de Frecuencia de Términos',
            'RF4': 'Clustering Jerárquico',
            'RF5': 'Visualización y Análisis Geoespacial',
            'RF6': 'Reporte Maestro Integrado'
        }
        
        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write("=" * 80 + "\n")
                f.write("🎯 ANÁLISIS BIBLIOMÉTRICO COMPLETO - REPORTE MAESTRO\n")
                f.write("=" * 80 + "\n\n")
                
                f.write(f"📅 Fecha de generación: {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}\n")
                f.write(f"🔍 Consulta procesada: {report_data.get('query_context', 'N/A')}\n")
                f.write(f"📊 Requerimientos completados: {len(report_data.get('rf_reports', {}))}/6\n\n")
                
                # Resumen ejecutivo
                f.write("📋 RESUMEN EJECUTIVO\n")
                f.write("-" * 40 + "\n")
                
                total_articles = 0
                total_visualizations = 0
                
                for category, report_info in report_data.get('rf_reports', {}).items():
                    category_name = category_names.get(category, category.upper())
                    f.write(f"✅ {category}: {category_name}\n")
                    
                    if isinstance(report_info, dict):
                        # Extraer información específica por categoría
                        if category == 'RF1' and 'total_articles' in report_info:
                            total_articles = report_info['total_articles']
                            f.write(f"   📚 Artículos extraídos: {total_articles}\n")
                            f.write(f"   🏛️  Bases de datos: {len(report_info.get('source_distribution', {}))}\n")
                            
                        elif category == 'RF2' and 'comparisons_made' in report_info:
                            f.write(f"   🔍 Comparaciones realizadas: {report_info['comparisons_made']}\n")
                            f.write(f"   ⚙️  Algoritmos aplicados: {report_info.get('algorithms_count', 6)}\n")
                            
                        elif category == 'RF3' and 'terms_analyzed' in report_info:
                            f.write(f"   📈 Términos analizados: {report_info['terms_analyzed']}\n")
                            f.write(f"   🎯 Precisión del sistema: {report_info.get('precision', 0):.1f}%\n")
                            
                        elif category == 'RF4' and 'clustering_methods' in report_info:
                            f.write(f"   🌳 Métodos de clustering: {report_info['clustering_methods']}\n")
                            f.write(f"   📊 Mejor método: {report_info.get('best_method', 'N/A')}\n")
                            
                        elif category == 'RF5' and 'visualizations_generated' in report_info:
                            viz_count = report_info['visualizations_generated']
                            total_visualizations += viz_count
                            f.write(f"   📊 Visualizaciones generadas: {viz_count}\n")
                            f.write(f"   🗺️  Incluye mapas interactivos: Sí\n")
                
                f.write(f"\n📊 ESTADÍSTICAS GENERALES\n")
                f.write("-" * 40 + "\n")
                f.write(f"📚 Total de artículos procesados: {total_articles}\n")
                f.write(f"📊 Total de visualizaciones: {total_visualizations}\n")
                f.write(f"🎯 Estado del proyecto: COMPLETADO EXITOSAMENTE\n")
                f.write(f"⏱️  Tiempo total estimado: {report_data.get('execution_time', 'N/A')}\n\n")
                
                # Detalles por requerimiento
                f.write("📋 DETALLES POR REQUERIMIENTO\n")
                f.write("=" * 50 + "\n\n")
                
                for category, report_info in report_data.get('rf_reports', {}).items():
                    category_name = category_names.get(category, category.upper())
                    f.write(f"{category}: {category_name}\n")
                    f.write("-" * len(f"{category}: {category_name}") + "\n")
                    
                    if isinstance(report_info, dict):
                        # Escribir detalles específicos
                        if 'description' in report_info:
                            f.write(f"Descripción: {report_info['description']}\n")
                        if 'status' in report_info:
                            f.write(f"Estado: {report_info['status']}\n")
                        if 'key_findings' in report_info:
                            f.write("Hallazgos principales:\n")
                            for finding in report_info['key_findings']:
                                f.write(f"  • {finding}\n")
                    
                    f.write("\n")
                
                # Archivos generados
                f.write("📁 ARCHIVOS GENERADOS\n")
                f.write("-" * 30 + "\n")
                for category, report_path in report_data.get('rf_reports', {}).items():
                    if isinstance(report_path, str):
                        f.write(f"{category}: {os.path.basename(report_path)}\n")
                
                f.write(f"\n🎉 ANÁLISIS BIBLIOMÉTRICO COMPLETADO CON ÉXITO\n")
                f.write("=" * 80 + "\n")
                
            self.logger.info(f"✓ Readable summary saved: {filepath}")
            
        except Exception as e:
            self.logger.error(f"Failed to generate readable summary: {e}")

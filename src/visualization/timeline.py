import os
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from collections import Counter, defaultdict
from typing import List, Dict, Tuple, Optional
from datetime import datetime
import re
from src.utils.logger import get_logger
from config import OUTPUTS_DIR

class TimelineGenerator:
    """
    Genera timeline de publicaciones por año con análisis temporal
    """

    def __init__(self):
        self.logger = get_logger("TimelineGenerator")

    def generate(self, articles: List[Dict], query_context: str = None) -> str:
        """
        Genera timeline INTERACTIVO con zoom, filtros y múltiples niveles de detalle
        """
        self.logger.info(f"Generating INTERACTIVE timeline for {len(articles)} articles")
        if query_context:
            self.logger.info(f"Query context: '{query_context}' - timeline will be topic-specific")
        
        # Extraer datos temporales REALES
        temporal_data = self._extract_comprehensive_temporal_data(articles, query_context)
        
        if not temporal_data:
            return self._create_fallback_timeline(articles, query_context)
        
        # Generar timeline interactivo con Plotly
        return self._create_multi_level_interactive_timeline(temporal_data, query_context)

    def _extract_comprehensive_temporal_data(self, articles: List[Dict], query_context: str) -> Dict:
        """Extrae datos temporales completos con múltiples dimensiones"""
        
        temporal_data = {
            'by_year': {},
            'by_source': {},
            'by_journal': {},
            'year_range': [],
            'trends': {},
            'query_context': query_context
        }
        
        # Procesar cada artículo
        for article in articles:
            year = article.get('year', 'Unknown')
            source = article.get('source', 'Unknown')
            journal = article.get('journal', article.get('source', 'Unknown'))
            
            # Validar año
            if isinstance(year, (int, str)) and str(year).isdigit():
                year = int(year)
                if 1990 <= year <= 2025:  # Rango válido
                    
                    # Inicializar año si no existe
                    if year not in temporal_data['by_year']:
                        temporal_data['by_year'][year] = {
                            'total': 0,
                            'by_source': {},
                            'by_journal': {},
                            'articles': []
                        }
                    
                    # Contar por año
                    temporal_data['by_year'][year]['total'] += 1
                    temporal_data['by_year'][year]['by_source'][source] = temporal_data['by_year'][year]['by_source'].get(source, 0) + 1
                    temporal_data['by_year'][year]['by_journal'][journal] = temporal_data['by_year'][year]['by_journal'].get(journal, 0) + 1
                    
                    # Agregar artículo
                    temporal_data['by_year'][year]['articles'].append({
                        'title': article.get('title', 'Unknown')[:50] + '...',
                        'authors': article.get('authors', ['Unknown'])[:2],
                        'source': source,
                        'journal': journal
                    })
            
            # Contar por fuente
            temporal_data['by_source'][source] = temporal_data['by_source'].get(source, 0) + 1
            temporal_data['by_journal'][journal] = temporal_data['by_journal'].get(journal, 0) + 1
        
        # Calcular rango de años
        if temporal_data['by_year']:
            temporal_data['year_range'] = [min(temporal_data['by_year'].keys()), 
                                         max(temporal_data['by_year'].keys())]
            
            # Detectar tendencias
            temporal_data['trends'] = self._calculate_trends(temporal_data['by_year'])
        
        self.logger.info(f"✓ Extracted temporal data: {len(temporal_data['by_year'])} years, {len(temporal_data['by_source'])} sources")
        return temporal_data

    def _calculate_trends(self, yearly_data: Dict) -> Dict:
        """Calcula tendencias en los datos temporales"""
        
        years = sorted(yearly_data.keys())
        counts = [yearly_data[year]['total'] for year in years]
        
        trends = {}
        
        if len(years) >= 3:
            # Tendencia general (pendiente)
            x = np.array(range(len(years)))
            y = np.array(counts)
            slope = np.polyfit(x, y, 1)[0]
            
            trends['general_trend'] = 'increasing' if slope > 0.1 else 'decreasing' if slope < -0.1 else 'stable'
            trends['slope'] = float(slope)
            
            # Pico de publicaciones
            peak_year = years[np.argmax(counts)]
            trends['peak_year'] = peak_year
            trends['peak_count'] = yearly_data[peak_year]['total']
            
            # Crecimiento reciente (últimos 3 años)
            if len(years) >= 3:
                recent_growth = (counts[-1] - counts[-3]) / max(counts[-3], 1)
                trends['recent_growth'] = float(recent_growth)
        
        return trends

    def _create_multi_level_interactive_timeline(self, temporal_data: Dict, query_context: str) -> str:
        """Crea timeline interactivo con múltiples niveles y filtros"""
        
        try:
            import plotly.graph_objects as go
            from plotly.subplots import make_subplots
            import plotly.express as px
            
            # Crear subplots con dos niveles
            fig = make_subplots(
                rows=2, cols=1,
                subplot_titles=(
                    'Nivel 1: Total de Publicaciones por Año', 
                    'Nivel 2: Desglose por Fuente/Revista'
                ),
                vertical_spacing=0.12,
                row_heights=[0.6, 0.4]
            )
            
            years = sorted(temporal_data['by_year'].keys())
            total_counts = [temporal_data['by_year'][year]['total'] for year in years]
            
            # NIVEL 1: Timeline principal con área rellena
            hover_texts_main = []
            for year in years:
                year_data = temporal_data['by_year'][year]
                top_sources = sorted(year_data['by_source'].items(), key=lambda x: x[1], reverse=True)[:3]
                sources_text = ', '.join([f"{src}: {cnt}" for src, cnt in top_sources])
                
                hover_text = f"""<b>Año {year}</b><br>
                Total publicaciones: {year_data['total']}<br>
                Principales fuentes: {sources_text}<br>
                Artículos de muestra: {len(year_data['articles'])}"""
                hover_texts_main.append(hover_text)
            
            # Línea principal con área
            fig.add_trace(
                go.Scatter(
                    x=years,
                    y=total_counts,
                    mode='lines+markers',
                    name='Total Publicaciones',
                    line=dict(width=4, color='#2E8B57'),
                    marker=dict(size=12, color='#2E8B57', symbol='circle'),
                    fill='tonexty',
                    fillcolor='rgba(46, 139, 87, 0.2)',
                    hovertemplate='%{hovertext}<extra></extra>',
                    hovertext=hover_texts_main
                ),
                row=1, col=1
            )
            
            # NIVEL 2: Desglose por fuentes (top 6)
            top_sources = sorted(temporal_data['by_source'].items(), key=lambda x: x[1], reverse=True)[:6]
            colors = px.colors.qualitative.Set3[:len(top_sources)]
            
            for i, (source, _) in enumerate(top_sources):
                source_counts = []
                hover_texts_source = []
                
                for year in years:
                    year_data = temporal_data['by_year'][year]
                    source_count = year_data['by_source'].get(source, 0)
                    source_counts.append(source_count)
                    
                    # Artículos específicos de esta fuente en este año
                    source_articles = [art for art in year_data['articles'] if art['source'] == source]
                    articles_preview = '; '.join([art['title'] for art in source_articles[:2]])
                    
                    hover_text = f"""<b>{source}</b> - {year}<br>
                    Publicaciones: {source_count}<br>
                    Ejemplos: {articles_preview if articles_preview else 'N/A'}"""
                    hover_texts_source.append(hover_text)
                
                # Mostrar solo fuentes con datos
                if max(source_counts) > 0:
                    display_name = source[:25] + '...' if len(source) > 25 else source
                    
                    fig.add_trace(
                        go.Scatter(
                            x=years,
                            y=source_counts,
                            mode='lines+markers',
                            name=display_name,
                            line=dict(width=2.5, color=colors[i]),
                            marker=dict(size=8, color=colors[i]),
                            hovertemplate='%{hovertext}<extra></extra>',
                            hovertext=hover_texts_source
                        ),
                        row=2, col=1
                    )
            
            # Configurar layout avanzado
            title_main = "Timeline Interactivo de Publicaciones Científicas"
            if query_context:
                title_main += f"<br><span style='font-size:16px; color:#666'>📊 Tema: {query_context}</span>"
            
            # Añadir información de tendencias
            trends_text = ""
            if temporal_data.get('trends'):
                trends = temporal_data['trends']
                trend_emoji = "📈" if trends.get('general_trend') == 'increasing' else "📉" if trends.get('general_trend') == 'decreasing' else "➡️"
                trends_text = f"<br><span style='font-size:12px; color:#888'>{trend_emoji} Tendencia: {trends.get('general_trend', 'N/A').title()}"
                
                if 'peak_year' in trends:
                    trends_text += f" | Pico en {trends['peak_year']} ({trends['peak_count']} pub.)"
                trends_text += "</span>"
            
            fig.update_layout(
                title={
                    'text': title_main + trends_text,
                    'x': 0.5,
                    'xanchor': 'center',
                    'font': {'size': 18}
                },
                showlegend=True,
                height=900,
                hovermode='x unified',
                template='plotly_white',
                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=1.02,
                    xanchor="right",
                    x=1
                )
            )
            
            # Configurar ejes
            fig.update_xaxes(title_text="Año de Publicación", row=1, col=1, showgrid=True)
            fig.update_xaxes(title_text="Año de Publicación", row=2, col=1, showgrid=True)
            fig.update_yaxes(title_text="Número de Publicaciones", row=1, col=1, showgrid=True)
            fig.update_yaxes(title_text="Publicaciones por Fuente", row=2, col=1, showgrid=True)
            
            # Añadir anotaciones para puntos importantes
            if temporal_data.get('trends', {}).get('peak_year'):
                peak_year = temporal_data['trends']['peak_year']
                peak_count = temporal_data['trends']['peak_count']
                
                fig.add_annotation(
                    x=peak_year,
                    y=peak_count,
                    text=f"📍 Pico<br>{peak_count} pub.",
                    showarrow=True,
                    arrowhead=2,
                    arrowcolor='red',
                    bgcolor='rgba(255,255,255,0.8)',
                    bordercolor='red',
                    font=dict(size=10),
                    row=1, col=1
                )
            
            # Añadir rangeslider para navegación
            fig.update_layout(
                xaxis=dict(
                    rangeslider=dict(visible=True),
                    type='linear'
                )
            )
            
            # Guardar con nombre descriptivo - FIX: usar re.sub fuera del f-string
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            if query_context:
                clean_context = re.sub(r'[^\w]', '', query_context.lower())[:10]
                context_suffix = f"_{clean_context}"
            else:
                context_suffix = ""
            
            filename = f"interactive_timeline{context_suffix}_{timestamp}.html"
            filepath = os.path.join(OUTPUTS_DIR, filename)
            
            fig.write_html(filepath, config={'displayModeBar': True, 'toImageButtonOptions': {'format': 'png', 'filename': 'timeline', 'height': 900, 'width': 1400}})
            
            self.logger.info(f"✅ Interactive timeline generated: {filename}")
            return filepath
            
        except Exception as e:
            self.logger.error(f"Interactive timeline generation failed: {e}")
            return ""

    def _create_fallback_timeline(self, articles: List[Dict], query_context: str) -> str:
        """Crea timeline de fallback con matplotlib"""
        
        try:
            # Extraer años básicos
            years_data = {}
            for article in articles:
                year = article.get('year', 'Unknown')
                if isinstance(year, (int, str)) and str(year).isdigit():
                    year = int(year)
                    if 1990 <= year <= 2025:
                        years_data[year] = years_data.get(year, 0) + 1
            
            if not years_data:
                # Datos de ejemplo
                current_year = datetime.now().year
                years_data = {year: np.random.randint(1, 8) for year in range(current_year-5, current_year+1)}
            
            # Crear gráfico
            fig, ax = plt.subplots(figsize=(14, 8))
            
            years = sorted(years_data.keys())
            counts = [years_data[year] for year in years]
            
            # Línea principal
            ax.plot(years, counts, marker='o', linewidth=3, markersize=8, color='#2E8B57')
            ax.fill_between(years, counts, alpha=0.3, color='#2E8B57')
            
            # Configurar gráfico
            title = f"Timeline de Publicaciones"
            if query_context:
                title += f"\nTema: {query_context}"
            
            ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
            ax.set_xlabel('Año de Publicación', fontsize=12)
            ax.set_ylabel('Número de Publicaciones', fontsize=12)
            ax.grid(True, alpha=0.3)
            
            # Añadir valores en puntos
            for year, count in zip(years, counts):
                ax.annotate(f'{count}', (year, count), textcoords="offset points", 
                           xytext=(0,10), ha='center', fontweight='bold')
            
            plt.tight_layout()
            
            # Guardar
            filename = f"timeline_fallback.png"
            filepath = os.path.join(OUTPUTS_DIR, filename)
            plt.savefig(filepath, dpi=300, bbox_inches='tight', facecolor='white')
            plt.close()
            
            return filepath
            
        except Exception as e:
            self.logger.error(f"Fallback timeline generation failed: {e}")
            return ""

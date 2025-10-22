import numpy as np
from typing import List, Dict, Tuple
from sklearn.metrics import silhouette_score, adjusted_rand_score
from scipy.stats import pearsonr
import time
from src.utils.logger import get_logger

class MetricsCalculator:
    """
    Comprehensive metrics calculation for bibliometric analysis.
    Provides evaluation metrics for clustering, similarity, and general statistics.
    """

    def __init__(self):
        self.logger = get_logger("MetricsCalculator")

    def calculate_clustering_metrics(self, vectors: np.ndarray, labels: np.ndarray) -> Dict:
        """Calculate comprehensive clustering evaluation metrics"""
        metrics = {}
        
        try:
            # Silhouette Score
            if len(set(labels)) > 1:
                silhouette = silhouette_score(vectors, labels)
                metrics['silhouette_score'] = silhouette
            else:
                metrics['silhouette_score'] = 0.0
            
            # Intra-cluster and inter-cluster distances
            intra_distances, inter_distances = self._calculate_cluster_distances(vectors, labels)
            metrics['avg_intra_cluster_distance'] = np.mean(intra_distances) if intra_distances else 0
            metrics['avg_inter_cluster_distance'] = np.mean(inter_distances) if inter_distances else 0
            
            # Cluster sizes
            unique_labels, counts = np.unique(labels, return_counts=True)
            metrics['cluster_sizes'] = dict(zip(unique_labels.tolist(), counts.tolist()))
            metrics['n_clusters'] = len(unique_labels)
            
        except Exception as e:
            self.logger.error(f"Clustering metrics calculation failed: {e}")
            metrics = {'silhouette_score': 0.0, 'n_clusters': 0}
        
        return metrics

    def calculate_similarity_statistics(self, similarity_scores: List[float]) -> Dict:
        """Calculate statistics for similarity score distributions"""
        if not similarity_scores:
            return {}
        
        scores = np.array(similarity_scores)
        
        return {
            'mean': float(np.mean(scores)),
            'median': float(np.median(scores)),
            'std': float(np.std(scores)),
            'min': float(np.min(scores)),
            'max': float(np.max(scores)),
            'q25': float(np.percentile(scores, 25)),
            'q75': float(np.percentile(scores, 75)),
            'count': len(scores)
        }

    def calculate_performance_metrics(self, start_time: float, end_time: float, 
                                    n_articles: int) -> Dict:
        """Calculate performance and efficiency metrics"""
        execution_time = end_time - start_time
        
        return {
            'execution_time_seconds': execution_time,
            'execution_time_formatted': self._format_time(execution_time),
            'articles_per_second': n_articles / execution_time if execution_time > 0 else 0,
            'total_articles': n_articles
        }

    def calculate_data_quality_metrics(self, articles: List[Dict]) -> Dict:
        """Calculate data quality and completeness metrics"""
        if not articles:
            return {}
        
        total = len(articles)
        
        # Field completeness
        fields = ['title', 'authors', 'abstract', 'year', 'doi', 'keywords', 'journal']
        completeness = {}
        
        for field in fields:
            count = sum(1 for article in articles if article.get(field))
            completeness[f'{field}_completeness'] = count / total
        
        # Data quality indicators
        quality_metrics = {
            'total_articles': total,
            'avg_abstract_length': self._avg_abstract_length(articles),
            'avg_authors_per_article': self._avg_authors_count(articles),
            'unique_sources': len(set(article.get('source', '') for article in articles)),
            'articles_with_doi': sum(1 for article in articles if article.get('doi')),
            'year_range': self._get_year_range(articles)
        }
        
        return {**completeness, **quality_metrics}

    def _calculate_cluster_distances(self, vectors: np.ndarray, labels: np.ndarray) -> Tuple[List, List]:
        """Calculate intra-cluster and inter-cluster distances"""
        from sklearn.metrics.pairwise import euclidean_distances
        
        distances = euclidean_distances(vectors)
        intra_distances = []
        inter_distances = []
        
        for i in range(len(vectors)):
            for j in range(i + 1, len(vectors)):
                if labels[i] == labels[j]:
                    intra_distances.append(distances[i, j])
                else:
                    inter_distances.append(distances[i, j])
        
        return intra_distances, inter_distances

    def _format_time(self, seconds: float) -> str:
        """Format execution time in readable format"""
        if seconds < 60:
            return f"{seconds:.1f}s"
        elif seconds < 3600:
            minutes = seconds // 60
            seconds = seconds % 60
            return f"{minutes:.0f}m {seconds:.0f}s"
        else:
            hours = seconds // 3600
            minutes = (seconds % 3600) // 60
            seconds = seconds % 60
            return f"{hours:.0f}h {minutes:.0f}m {seconds:.0f}s"

    def _avg_abstract_length(self, articles: List[Dict]) -> float:
        """Calculate average abstract length in words"""
        lengths = []
        for article in articles:
            abstract = article.get('abstract', '')
            if abstract:
                lengths.append(len(abstract.split()))
        
        return sum(lengths) / len(lengths) if lengths else 0.0

    def _avg_authors_count(self, articles: List[Dict]) -> float:
        """Calculate average number of authors per article"""
        counts = []
        for article in articles:
            authors = article.get('authors', [])
            if isinstance(authors, list):
                counts.append(len(authors))
        
        return sum(counts) / len(counts) if counts else 0.0

    def _get_year_range(self, articles: List[Dict]) -> str:
        """Get year range from articles"""
        years = []
        for article in articles:
            year = article.get('year')
            if isinstance(year, int) and 1950 <= year <= 2030:
                years.append(year)
        
        if years:
            return f"{min(years)}-{max(years)}"
        return "Unknown"

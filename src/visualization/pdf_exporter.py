import os
from datetime import datetime
from typing import List, Dict
from reportlab.lib.pagesizes import letter, A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, PageBreak, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
from src.utils.logger import get_logger
from config import OUTPUTS_DIR

class PDFExporter:
    """
    Exports bibliometric analysis results to comprehensive PDF report.
    Includes visualizations, statistics, and analysis summaries.
    """

    def __init__(self):
        self.logger = get_logger("PDFExporter")
        self.styles = getSampleStyleSheet()
        self._setup_custom_styles()

    def _setup_custom_styles(self):
        """Setup custom paragraph styles for the report"""
        self.styles.add(ParagraphStyle(
            name='CustomTitle',
            parent=self.styles['Heading1'],
            fontSize=24,
            spaceAfter=30,
            alignment=1,  # Center
            textColor=colors.darkblue
        ))
        
        self.styles.add(ParagraphStyle(
            name='SectionHeader',
            parent=self.styles['Heading2'],
            fontSize=16,
            spaceAfter=12,
            spaceBefore=20,
            textColor=colors.darkblue
        ))

    def export(self, articles: List[Dict], visualization_paths: List[str]) -> str:
        """
        Export comprehensive PDF report.
        
        Args:
            articles: List of analyzed articles
            visualization_paths: Paths to generated visualizations
            
        Returns:
            Path to generated PDF report
        """
        self.logger.info("Generating comprehensive PDF report...")
        
        # Generate report filename with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"bibliometric_report_{timestamp}.pdf"
        filepath = os.path.join(OUTPUTS_DIR, filename)
        
        # Create PDF document
        doc = SimpleDocTemplate(filepath, pagesize=A4)
        story = []
        
        # Build report content
        story.extend(self._create_title_page(articles))
        story.extend(self._create_executive_summary(articles))
        story.extend(self._create_data_overview(articles))
        story.extend(self._create_visualizations_section(visualization_paths))
        story.extend(self._create_statistical_analysis(articles))
        story.extend(self._create_methodology_section())
        
        # Build PDF
        try:
            doc.build(story)
            self.logger.info(f"✓ PDF report generated: {filepath}")
            return filepath
            
        except Exception as e:
            self.logger.error(f"PDF generation failed: {e}")
            return ""

    def _create_title_page(self, articles: List[Dict]) -> List:
        """Create report title page"""
        story = []
        
        # Title
        title = Paragraph("Bibliometric Analysis Report", self.styles['CustomTitle'])
        story.append(title)
        story.append(Spacer(1, 0.5*inch))
        
        # Subtitle with date
        date_str = datetime.now().strftime("%B %d, %Y")
        subtitle = Paragraph(f"Generated on {date_str}", self.styles['Heading3'])
        story.append(subtitle)
        story.append(Spacer(1, 0.3*inch))
        
        # Summary statistics
        stats_data = [
            ["Metric", "Value"],
            ["Total Articles Analyzed", str(len(articles))],
            ["Databases Scraped", "ACM, SAGE, ScienceDirect"],
            ["Analysis Methods", "6 Similarity Algorithms, Clustering, Frequency Analysis"],
        ]
        
        table = Table(stats_data, colWidths=[3*inch, 2*inch])
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 14),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
            ('GRID', (0, 0), (-1, -1), 1, colors.black)
        ]))
        
        story.append(table)
        story.append(PageBreak())
        
        return story

    def _create_executive_summary(self, articles: List[Dict]) -> List:
        """Create executive summary section"""
        story = []
        
        story.append(Paragraph("Executive Summary", self.styles['SectionHeader']))
        
        # Calculate key metrics
        total_articles = len(articles)
        unique_authors = len(set(author for article in articles 
                                for author in article.get('authors', [])))
        year_range = self._get_year_range(articles)
        countries = len(set(article.get('country', 'Unknown') for article in articles 
                          if article.get('country') != 'Unknown'))
        
        summary_text = f"""
        This report presents a comprehensive bibliometric analysis of {total_articles} 
        scientific articles retrieved through automated web scraping from leading academic 
        databases (ACM Digital Library, SAGE Journals, and ScienceDirect).
        
        <b>Key Findings:</b><br/>
        • <b>Temporal Coverage:</b> Publications spanning {year_range}<br/>
        • <b>Geographic Reach:</b> {countries} countries represented<br/>
        • <b>Author Diversity:</b> {unique_authors} unique authors identified<br/>
        • <b>Analysis Depth:</b> 6 similarity algorithms applied, hierarchical clustering performed<br/>
        
        The analysis employed both classical text similarity measures (Levenshtein distance, 
        Cosine similarity, Jaccard similarity, Jaro-Winkler) and modern AI-based approaches 
        (Sentence-BERT, OpenAI embeddings) to provide comprehensive semantic analysis of 
        scientific abstracts.
        """
        
        story.append(Paragraph(summary_text, self.styles['Normal']))
        story.append(Spacer(1, 0.3*inch))
        
        return story

    def _create_data_overview(self, articles: List[Dict]) -> List:
        """Create data overview section"""
        story = []
        
        story.append(Paragraph("Data Overview", self.styles['SectionHeader']))
        
        # Source distribution
        source_counts = {}
        for article in articles:
            source = article.get('source', 'Unknown')
            source_counts[source] = source_counts.get(source, 0) + 1
        
        # Create source table
        source_data = [["Database", "Articles", "Percentage"]]
        for source, count in sorted(source_counts.items()):
            percentage = f"{(count/len(articles))*100:.1f}%"
            source_data.append([source, str(count), percentage])
        
        source_table = Table(source_data, colWidths=[2*inch, 1*inch, 1*inch])
        source_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.darkblue),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 12),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.lightblue),
            ('GRID', (0, 0), (-1, -1), 1, colors.black)
        ]))
        
        story.append(source_table)
        story.append(Spacer(1, 0.2*inch))
        
        return story

    def _create_visualizations_section(self, visualization_paths: List[str]) -> List:
        """Add visualizations to the report"""
        story = []
        
        story.append(Paragraph("Visualizations", self.styles['SectionHeader']))
        
        for viz_path in visualization_paths:
            if viz_path and os.path.exists(viz_path):
                try:
                    # Add image with caption
                    filename = os.path.basename(viz_path)
                    caption = self._generate_caption(filename)
                    
                    story.append(Paragraph(caption, self.styles['Heading4']))
                    
                    # Resize image to fit page
                    img = Image(viz_path)
                    img.drawHeight = 4*inch
                    img.drawWidth = 6*inch
                    
                    story.append(img)
                    story.append(Spacer(1, 0.2*inch))
                    
                except Exception as e:
                    self.logger.warning(f"Could not include visualization {viz_path}: {e}")
        
        return story

    def _create_statistical_analysis(self, articles: List[Dict]) -> List:
        """Create statistical analysis section"""
        story = []
        
        story.append(Paragraph("Statistical Analysis", self.styles['SectionHeader']))
        
        # Year distribution
        year_dist = {}
        for article in articles:
            year = article.get('year', 'Unknown')
            if isinstance(year, int) and 2000 <= year <= 2030:
                year_dist[year] = year_dist.get(year, 0) + 1
        
        if year_dist:
            # Most productive years
            top_years = sorted(year_dist.items(), key=lambda x: x[1], reverse=True)[:3]
            years_text = ", ".join([f"{year} ({count} articles)" for year, count in top_years])
            
            stats_text = f"""
            <b>Temporal Distribution:</b><br/>
            Most productive years: {years_text}<br/>
            
            <b>Content Analysis:</b><br/>
            • Average abstract length: {self._avg_abstract_length(articles)} words<br/>
            • Articles with keywords: {self._count_articles_with_keywords(articles)}<br/>
            • Most common terms identified through TF-IDF and YAKE algorithms<br/>
            """
            
            story.append(Paragraph(stats_text, self.styles['Normal']))
        
        return story

    def _create_methodology_section(self) -> List:
        """Create methodology section"""
        story = []
        
        story.append(Paragraph("Methodology", self.styles['SectionHeader']))
        
        methodology_text = """
        <b>Data Collection:</b><br/>
        • Web scraping using Selenium WebDriver with ethical rate limiting<br/>
        • Real-time extraction from ACM Digital Library, SAGE Journals, ScienceDirect<br/>
        • Automated deduplication using fuzzy string matching (95% threshold)<br/>
        
        <b>Similarity Analysis:</b><br/>
        • Classical algorithms: Levenshtein, Cosine (TF-IDF), Jaccard, Jaro-Winkler<br/>
        • AI-based: Sentence-BERT embeddings, OpenAI text-embedding-3-small<br/>
        • Mathematical explanations provided for all algorithms<br/>
        
        <b>Clustering:</b><br/>
        • Hierarchical clustering with Single, Complete, and Average linkage<br/>
        • Evaluation using Silhouette score and Cophenetic correlation<br/>
        • Dendrogram visualization for cluster structure analysis<br/>
        
        <b>Quality Assurance:</b><br/>
        • Data validation for required fields and format consistency<br/>
        • Error handling and logging throughout the pipeline<br/>
        • Raw HTML caching for debugging and verification<br/>
        """
        
        story.append(Paragraph(methodology_text, self.styles['Normal']))
        
        return story

    def _generate_caption(self, filename: str) -> str:
        """Generate caption for visualization"""
        captions = {
            'geographic_heatmap': 'Geographic Distribution of Publications',
            'wordcloud': 'Most Frequent Terms in Abstracts',
            'timeline': 'Publication Timeline by Year and Journal',
            'dendrogram': 'Hierarchical Clustering Dendrogram'
        }
        
        for key, caption in captions.items():
            if key in filename.lower():
                return caption
        
        return filename.replace('_', ' ').title()

    def _get_year_range(self, articles: List[Dict]) -> str:
        """Get year range from articles"""
        years = []
        for article in articles:
            year = article.get('year')
            if isinstance(year, int) and 2000 <= year <= 2030:
                years.append(year)
        
        if years:
            return f"{min(years)}-{max(years)}"
        return "Unknown"

    def _avg_abstract_length(self, articles: List[Dict]) -> int:
        """Calculate average abstract length"""
        lengths = []
        for article in articles:
            abstract = article.get('abstract', '')
            if abstract:
                lengths.append(len(abstract.split()))
        
        return int(sum(lengths) / len(lengths)) if lengths else 0

    def _count_articles_with_keywords(self, articles: List[Dict]) -> str:
        """Count articles with keywords"""
        count = sum(1 for article in articles if article.get('keywords'))
        percentage = (count / len(articles)) * 100 if articles else 0
        return f"{count} ({percentage:.1f}%)"

import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize
from typing import List, Set
from src.utils.logger import get_logger

class TextProcessor:
    """
    Comprehensive text preprocessing for scientific abstracts.
    
    Features:
    - Lowercasing and punctuation removal
    - Stop word removal (English + academic terms)
    - Stemming and lemmatization
    - Scientific notation handling
    - Citation and reference cleaning
    """

    def __init__(self):
        self.logger = get_logger("TextProcessor")
        self._download_nltk_data()
        self.stemmer = PorterStemmer()
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = self._build_stop_words()

    def _download_nltk_data(self):
        """Download required NLTK data"""
        try:
            nltk.download('punkt', quiet=True)
            nltk.download('stopwords', quiet=True)
            nltk.download('wordnet', quiet=True)
            nltk.download('averaged_perceptron_tagger', quiet=True)
        except:
            self.logger.warning("Some NLTK data downloads failed")

    def _build_stop_words(self) -> Set[str]:
        """Build comprehensive stop words set"""
        try:
            english_stops = set(stopwords.words('english'))
        except:
            english_stops = set()
        
        # Add academic and scientific stop words
        academic_stops = {
            'study', 'research', 'paper', 'article', 'analysis', 'method', 'approach',
            'result', 'conclusion', 'finding', 'present', 'propose', 'show', 'demonstrate',
            'investigate', 'examine', 'explore', 'discuss', 'review', 'survey', 'overview',
            'furthermore', 'moreover', 'however', 'therefore', 'thus', 'hence', 'accordingly',
            'et', 'al', 'fig', 'figure', 'table', 'section', 'chapter', 'appendix'
        }
        
        return english_stops.union(academic_stops)

    def preprocess(self, text: str, 
                  lowercase: bool = True,
                  remove_punctuation: bool = True,
                  remove_stopwords: bool = True,
                  stem: bool = True,
                  lemmatize: bool = False) -> str:
        """
        Comprehensive text preprocessing pipeline.
        
        Args:
            text: Input text to process
            lowercase: Convert to lowercase
            remove_punctuation: Remove punctuation marks
            remove_stopwords: Remove stop words
            stem: Apply stemming
            lemmatize: Apply lemmatization (slower but more accurate)
            
        Returns:
            Processed text string
        """
        if not text or not isinstance(text, str):
            return ""
        
        processed = text
        
        # 1. Clean scientific notation and citations
        processed = self._clean_scientific_text(processed)
        
        # 2. Lowercase
        if lowercase:
            processed = processed.lower()
        
        # 3. Remove punctuation but keep word boundaries
        if remove_punctuation:
            processed = re.sub(r'[^\w\s]', ' ', processed)
        
        # 4. Normalize whitespace
        processed = re.sub(r'\s+', ' ', processed).strip()
        
        # 5. Tokenize
        try:
            tokens = word_tokenize(processed)
        except:
            tokens = processed.split()
        
        # 6. Remove stop words
        if remove_stopwords:
            tokens = [token for token in tokens if token not in self.stop_words]
        
        # 7. Filter short tokens
        tokens = [token for token in tokens if len(token) > 2]
        
        # 8. Stem or lemmatize
        if stem:
            tokens = [self.stemmer.stem(token) for token in tokens]
        elif lemmatize:
            tokens = [self.lemmatizer.lemmatize(token) for token in tokens]
        
        return ' '.join(tokens)

    def _clean_scientific_text(self, text: str) -> str:
        """Clean scientific notation, citations, and formatting"""
        # Remove citations like [1], (Smith et al., 2020), etc.
        text = re.sub(r'\[[0-9,\s-]+\]', '', text)
        text = re.sub(r'\([^)]*\d{4}[^)]*\)', '', text)
        
        # Remove URLs and DOIs
        text = re.sub(r'https?://[^\s]+', '', text)
        text = re.sub(r'doi:\s*[^\s]+', '', text)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Handle mathematical expressions and formulas
        text = re.sub(r'\$[^$]*\$', ' ', text)  # LaTeX math
        text = re.sub(r'[α-ωΑ-Ω]', ' ', text)  # Greek letters
        
        # Remove excessive numbers and scientific notation
        text = re.sub(r'\d+\.?\d*e[+-]?\d+', ' ', text)  # Scientific notation
        text = re.sub(r'\b\d+\.?\d*\b', ' ', text)  # Regular numbers
        
        return text

    def extract_ngrams(self, text: str, n: int = 2) -> List[str]:
        """Extract n-grams from preprocessed text"""
        tokens = self.preprocess(text).split()
        ngrams = []
        
        for i in range(len(tokens) - n + 1):
            ngram = ' '.join(tokens[i:i + n])
            ngrams.append(ngram)
        
        return ngrams

    def get_word_frequency(self, texts: List[str]) -> dict:
        """Calculate word frequency across multiple texts"""
        word_freq = {}
        
        for text in texts:
            processed = self.preprocess(text)
            words = processed.split()
            
            for word in words:
                word_freq[word] = word_freq.get(word, 0) + 1
        
        return dict(sorted(word_freq.items(), key=lambda x: x[1], reverse=True))

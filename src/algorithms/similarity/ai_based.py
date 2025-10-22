import numpy as np
from typing import List, Tuple, Optional
from src.utils.logger import get_logger
from config import OPENAI_API_KEY

class AISimilarity:
    """
    Implements AI-based similarity algorithms using modern embeddings.
    
    Algorithms:
    1. Sentence-BERT embeddings (all-MiniLM-L6-v2 or all-mpnet-base-v2)
    2. OpenAI embeddings (text-embedding-3-small) or Hugging Face transformers
    
    Technical Justification:
    - Sentence-BERT: Optimized for semantic similarity, captures context better than TF-IDF
    - OpenAI embeddings: State-of-the-art performance, trained on diverse scientific texts
    - Both methods encode semantic meaning rather than just lexical overlap
    """

    def __init__(self):
        self.logger = get_logger("AISimilarity")
        self.sentence_model = None
        self.openai_client = None
        self._load_models()

    def _load_models(self):
        """Initialize AI models with error handling"""
        try:
            # Load Sentence-BERT model
            from sentence_transformers import SentenceTransformer
            self.sentence_model = SentenceTransformer('all-MiniLM-L6-v2')
            self.logger.info("✓ Sentence-BERT model loaded")
        except Exception as e:
            self.logger.warning(f"Sentence-BERT model failed to load: {e}")
        
        try:
            # Initialize OpenAI client - Fixed initialization
            if OPENAI_API_KEY:
                import openai
                self.openai_client = openai.OpenAI(api_key=OPENAI_API_KEY)
                self.logger.info("✓ OpenAI client initialized")
            else:
                self.logger.warning("OpenAI API key not found")
        except Exception as e:
            self.logger.warning(f"OpenAI initialization failed: {e}")

    def calculate_all(self, text1: str, text2: str) -> List[Tuple]:
        """Calculate both AI-based similarity measures"""
        results = []
        
        # 1. Sentence-BERT embeddings
        sbert_score = self.sentence_bert_similarity(text1, text2)
        results.append(("Sentence-BERT Similarity", sbert_score))
        
        # 2. OpenAI embeddings
        openai_score = self.openai_embedding_similarity(text1, text2)
        results.append(("OpenAI Embeddings Similarity", openai_score))
        
        return results

    def sentence_bert_similarity(self, text1: str, text2: str) -> float:
        """
        Calculate semantic similarity using Sentence-BERT embeddings.
        
        Technical Details:
        - Model: all-MiniLM-L6-v2 (384 dimensions, 22.7M parameters)
        - Training: Siamese networks on sentence pairs
        - Advantage: Captures semantic similarity beyond keyword matching
        - Use case: Scientific abstracts with different terminology but similar concepts
        
        Mathematical Process:
        1. Encode texts to dense vectors: f(text) → R^384
        2. Calculate cosine similarity: cos(θ) = (v1·v2) / (||v1|| ||v2||)
        """
        if not self.sentence_model:
            self.logger.warning("Sentence-BERT model not available")
            return 0.0
        
        try:
            # Generate embeddings
            embeddings = self.sentence_model.encode([text1, text2])
            
            # Calculate cosine similarity
            from sklearn.metrics.pairwise import cosine_similarity
            similarity_matrix = cosine_similarity([embeddings[0]], [embeddings[1]])
            similarity = similarity_matrix[0][0]
            
            self.logger.debug(f"Sentence-BERT similarity: {similarity:.3f}")
            return float(similarity)
            
        except Exception as e:
            self.logger.error(f"Sentence-BERT calculation failed: {e}")
            return 0.0

    def openai_embedding_similarity(self, text1: str, text2: str) -> float:
        """
        Calculate similarity using OpenAI embeddings API.
        
        Technical Details:
        - Model: text-embedding-3-small (1536 dimensions)
        - Training: Large-scale diverse text corpus including scientific literature
        - Advantage: State-of-the-art performance, regularly updated
        - Cost: ~$0.00002 per 1K tokens (very affordable for research)
        
        Alternative: If API unavailable, fallback to SciBERT or similar local model
        """
        if not OPENAI_API_KEY or not self.openai_client:
            self.logger.warning("OpenAI API key not available, using fallback")
            return self._huggingface_fallback_similarity(text1, text2)
        
        try:
            # Get embeddings from OpenAI
            response1 = self.openai_client.embeddings.create(
                model="text-embedding-3-small",
                input=text1[:8000]
            )
            
            response2 = self.openai_client.embeddings.create(
                model="text-embedding-3-small", 
                input=text2[:8000]
            )
            
            # Extract embedding vectors
            embedding1 = np.array(response1.data[0].embedding)
            embedding2 = np.array(response2.data[0].embedding)
            
            # Calculate cosine similarity
            similarity = np.dot(embedding1, embedding2) / (np.linalg.norm(embedding1) * np.linalg.norm(embedding2))
            
            self.logger.debug(f"OpenAI embeddings similarity: {similarity:.3f}")
            return float(similarity)
            
        except Exception as e:
            self.logger.error(f"OpenAI embeddings failed: {e}")
            return self._huggingface_fallback_similarity(text1, text2)

    def _huggingface_fallback_similarity(self, text1: str, text2: str) -> float:
        """
        Fallback to local Hugging Face model if OpenAI unavailable.
        
        Uses SciBERT or similar scientific domain model for better performance
        on academic abstracts compared to general-purpose models.
        """
        try:
            from transformers import AutoTokenizer, AutoModel
            import torch
            
            # Use SciBERT for scientific texts
            model_name = "allenai/scibert_scivocab_uncased"
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModel.from_pretrained(model_name)
            
            # Tokenize and encode
            inputs1 = tokenizer(text1, return_tensors="pt", truncation=True, max_length=512)
            inputs2 = tokenizer(text2, return_tensors="pt", truncation=True, max_length=512)
            
            with torch.no_grad():
                outputs1 = model(**inputs1)
                outputs2 = model(**inputs2)
                
                # Use CLS token embeddings
                embedding1 = outputs1.last_hidden_state[:, 0, :].numpy()
                embedding2 = outputs2.last_hidden_state[:, 0, :].numpy()
            
            # Calculate cosine similarity
            from sklearn.metrics.pairwise import cosine_similarity
            similarity = cosine_similarity(embedding1, embedding2)[0][0]
            
            self.logger.debug(f"SciBERT fallback similarity: {similarity:.3f}")
            return float(similarity)
            
        except Exception as e:
            self.logger.error(f"Hugging Face fallback failed: {e}")
            return 0.5  # Return neutral similarity as last resort

    def get_model_info(self) -> dict:
        """Return information about loaded models for documentation"""
        info = {
            "sentence_bert": {
                "model": "all-MiniLM-L6-v2",
                "dimensions": 384,
                "parameters": "22.7M",
                "max_sequence_length": 256,
                "available": self.sentence_model is not None
            },
            "openai_embeddings": {
                "model": "text-embedding-3-small", 
                "dimensions": 1536,
                "max_tokens": 8191,
                "available": OPENAI_API_KEY is not None
            },
            "fallback": {
                "model": "SciBERT",
                "domain": "Scientific literature",
                "reason": "Better performance on academic abstracts"
            }
        }
        return info


"""
DSLIM (DistilBERT + Sentence Transformers) Keyword Extractor
Uses semantic similarity for keyword extraction
"""

import re
from typing import List, Dict, Tuple
import numpy as np
from sentence_transformers import SentenceTransformer, util
import torch


class DSLIMKeywordExtractor:
    """Extract keywords using DistilBERT + Sentence Transformers (DSLIM)"""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """Initialize DSLIM extractor with sentence transformer"""
        print(f"Loading DSLIM model: {model_name}...")
        self.model = SentenceTransformer(model_name)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self.model.to(self.device)
        print(f"✓ DSLIM model loaded on {self.device}\n")
    
    def extract_candidate_phrases(self, text: str, max_phrases: int = 100) -> List[str]:
        """Extract candidate keyword phrases from text"""
        # Split into sentences
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        
        candidates = []
        
        for sentence in sentences:
            # Extract noun phrases and important terms
            words = re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*|\b\w{4,}\b', sentence)
            candidates.extend(words)
        
        # Remove duplicates while preserving order
        unique_candidates = []
        seen = set()
        for phrase in candidates:
            if phrase.lower() not in seen:
                unique_candidates.append(phrase)
                seen.add(phrase.lower())
        
        return unique_candidates[:max_phrases]
    
    def score_keywords_semantic(self, text: str, candidates: List[str]) -> List[Dict]:
        """Score keywords using semantic similarity to document"""
        try:
            # Encode document
            doc_embedding = self.model.encode(text, convert_to_tensor=True)
            
            # Encode candidates
            candidate_embeddings = self.model.encode(candidates, convert_to_tensor=True)
            
            # Calculate cosine similarity
            similarities = util.pytorch_cos_sim(doc_embedding, candidate_embeddings)[0]
            
            scored_candidates = []
            for candidate, similarity_score in zip(candidates, similarities):
                similarity = float(similarity_score.item())
                scored_candidates.append({
                    'keyword': candidate,
                    'semantic_score': similarity,
                    'relevance': min(similarity * 1.2, 1.0)  # Boost relevance
                })
            
            return scored_candidates
        
        except Exception as e:
            print(f"Error scoring keywords: {e}")
            return []
    
    def extract_keywords(self, text: str, num_keywords: int = 20) -> List[Dict]:
        """Extract keywords using semantic similarity"""
        try:
            print("🔍 DSLIM: Extracting candidate phrases...")
            candidates = self.extract_candidate_phrases(text, max_phrases=100)
            print(f"   Found {len(candidates)} candidates\n")
            
            if not candidates:
                return []
            
            print("📊 DSLIM: Scoring with semantic similarity...")
            scored = self.score_keywords_semantic(text, candidates)
            
            # Sort by score
            scored.sort(key=lambda x: x['semantic_score'], reverse=True)
            
            print(f"✓ DSLIM extraction complete\n")
            
            return scored[:num_keywords]
        
        except Exception as e:
            print(f"❌ DSLIM extraction error: {e}")
            return []
    
    def get_extractor_info(self) -> Dict:
        """Get information about this extractor"""
        return {
            'name': 'DSLIM',
            'type': 'Semantic Similarity',
            'model': self.model.modules()[0] if hasattr(self.model, 'modules') else 'all-MiniLM-L6-v2',
            'description': 'Uses DistilBERT + Sentence Transformers for semantic keyword extraction'
        }

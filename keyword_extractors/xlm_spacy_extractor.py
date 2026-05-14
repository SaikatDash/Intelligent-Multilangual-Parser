"""
XLM-RoBERTa + SpaCy Combined Keyword Extractor
Combines transformer-based scoring with SpaCy NLP pipeline
"""

import re
from typing import List, Dict
import torch
from transformers import AutoTokenizer, AutoModelForMaskedLM
import spacy
from collections import Counter


class XLMSpacyKeywordExtractor:
    """Extract keywords combining XLM-RoBERTa and SpaCy"""
    
    def __init__(self, xlm_model: str = "FacebookAI/xlm-roberta-base", spacy_model: str = "en_core_web_sm"):
        """Initialize combined extractor"""
        print("Loading XLM-RoBERTa model...")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Load XLM
        self.xlm_tokenizer = AutoTokenizer.from_pretrained(xlm_model)
        self.xlm_model = AutoModelForMaskedLM.from_pretrained(xlm_model).to(self.device)
        self.xlm_model.eval()
        
        print(f"✓ XLM-RoBERTa loaded on {self.device}")
        
        # Load SpaCy
        print("Loading SpaCy model...")
        try:
            self.nlp = spacy.load(spacy_model)
        except OSError:
            print(f"  SpaCy model not found. Installing {spacy_model}...")
            import subprocess
            subprocess.run(["python", "-m", "spacy", "download", spacy_model], check=False)
            self.nlp = spacy.load(spacy_model)
        
        print(f"✓ SpaCy model loaded\n")
    
    def extract_spacy_entities(self, text: str) -> List[str]:
        """Extract entities using SpaCy NLP"""
        doc = self.nlp(text[:1000000])  # Limit text
        entities = set()
        
        # Get named entities
        for ent in doc.ents:
            if len(ent.text) > 2:
                entities.add(ent.text)
        
        # Get noun chunks
        for chunk in doc.noun_chunks:
            if len(chunk.text) > 2:
                entities.add(chunk.text)
        
        return list(entities)
    
    def score_with_xlm(self, keyword: str, context: str) -> float:
        """Score keyword using XLM masked language model"""
        try:
            # Find keyword in context
            context_lower = context.lower()
            keyword_lower = keyword.lower()
            
            pos = context_lower.find(keyword_lower)
            if pos == -1:
                return 0.3
            
            # Create context window
            start = max(0, pos - 30)
            end = min(len(context), pos + len(keyword_lower) + 30)
            window = context[start:end]
            
            # Create masked input
            masked_text = window.replace(keyword, "[MASK]", 1)
            
            inputs = self.xlm_tokenizer(
                masked_text,
                return_tensors="pt",
                max_length=128,
                truncation=True,
                padding=True
            )
            
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = self.xlm_model(**inputs)
                logits = outputs.logits
            
            # Find mask position
            mask_index = (inputs["input_ids"] == self.xlm_tokenizer.mask_token_id).nonzero(as_tuple=True)[1]
            
            if len(mask_index) == 0:
                return 0.5
            
            mask_index = mask_index[0].item()
            probs = torch.softmax(logits[0, mask_index, :], dim=-1)
            max_prob = float(torch.max(probs).item())
            
            return min(max(max_prob, 0.1), 1.0)
        
        except Exception as e:
            print(f"  XLM scoring error: {e}")
            return 0.5
    
    def extract_keywords(self, text: str, num_keywords: int = 20) -> List[Dict]:
        """Extract keywords using XLM + SpaCy"""
        try:
            print("🔍 XLM-SpaCy: Extracting entities with SpaCy...")
            candidates = self.extract_spacy_entities(text)
            print(f"   Found {len(candidates)} candidates\n")
            
            if not candidates:
                return []
            
            print("📊 XLM-SpaCy: Scoring with XLM-RoBERTa...")
            keywords = []
            text_lower = text.lower()
            
            for i, candidate in enumerate(candidates):
                # XLM score
                xlm_score = self.score_with_xlm(candidate, text)
                
                # Frequency score
                frequency = text_lower.count(candidate.lower())
                freq_score = min(frequency / 10.0, 1.0)
                
                # Length score
                length_score = min(len(candidate) / 20.0, 1.0)
                
                # Combined score
                combined = (xlm_score * 0.5) + (freq_score * 0.3) + (length_score * 0.2)
                
                keywords.append({
                    'keyword': candidate,
                    'xlm_score': xlm_score,
                    'frequency': frequency,
                    'combined_score': combined
                })
                
                if (i + 1) % 5 == 0:
                    print(f"   Scored {i + 1}/{len(candidates)}...")
            
            # Sort by combined score
            keywords.sort(key=lambda x: x['combined_score'], reverse=True)
            
            print(f"✓ XLM-SpaCy extraction complete\n")
            
            return keywords[:num_keywords]
        
        except Exception as e:
            print(f"❌ XLM-SpaCy extraction error: {e}")
            return []
    
    def get_extractor_info(self) -> Dict:
        """Get information about this extractor"""
        return {
            'name': 'XLM-SpaCy',
            'type': 'Hybrid (Transformer + NLP)',
            'xlm_model': 'FacebookAI/xlm-roberta-base',
            'spacy_model': 'en_core_web_sm',
            'description': 'Combines XLM-RoBERTa masked language model with SpaCy NER and noun chunks'
        }

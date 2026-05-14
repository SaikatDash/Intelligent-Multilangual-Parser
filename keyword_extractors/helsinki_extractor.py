"""
Helsinki NLP Models Keyword Extractor
Uses Named Entity Recognition and multi-lingual models
"""

import re
from typing import List, Dict
from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline
import torch


class HelsinkiKeywordExtractor:
    """Extract keywords using Helsinki NLP models (NER-based)"""
    
    def __init__(self, model_name: str = "xlm-roberta-large-finetuned-conll03-english"):
        """Initialize Helsinki extractor with NER model"""
        print(f"Loading Helsinki NER model: {model_name}...")
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Load NER pipeline
        self.ner_pipeline = pipeline(
            "token-classification",
            model=model_name,
            device=0 if str(self.device) == 'cuda' else -1,
            aggregation_strategy="simple"
        )
        
        print(f"✓ Helsinki model loaded on {self.device}\n")
    
    def extract_entities(self, text: str) -> List[Dict]:
        """Extract named entities using NER"""
        try:
            # Split text into chunks for better processing
            sentences = re.split(r'[.!?]+', text)
            sentences = [s.strip() for s in sentences if s.strip()]
            
            all_entities = []
            entity_freq = {}
            
            for sentence in sentences:
                # Get entities from sentence
                entities = self.ner_pipeline(sentence[:512])  # Limit input length
                
                for entity in entities:
                    entity_text = entity.get('word', '').strip()
                    entity_label = entity.get('entity_group', 'OTHER')
                    score = entity.get('score', 0)
                    
                    # Filter meaningful entities
                    if len(entity_text) > 2 and score > 0.5:
                        key = entity_text.lower()
                        if key not in entity_freq:
                            entity_freq[key] = {
                                'text': entity_text,
                                'label': entity_label,
                                'count': 0,
                                'score': score
                            }
                        entity_freq[key]['count'] += 1
                        entity_freq[key]['score'] = max(entity_freq[key]['score'], score)
            
            # Convert to list and sort
            result = list(entity_freq.values())
            result.sort(key=lambda x: (x['count'], x['score']), reverse=True)
            
            return result
        
        except Exception as e:
            print(f"Error extracting entities: {e}")
            return []
    
    def extract_noun_phrases(self, text: str) -> List[str]:
        """Extract noun phrases as additional keywords"""
        # Simple noun phrase extraction using patterns
        noun_patterns = [
            r'\b(?:the\s+)?(?:\w+\s+)*\w+\s+(?:analysis|system|model|data|process|method|approach)\b',
            r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b',  # Proper nouns
            r'\b(?:machine\s+)?learning\b',
            r'\b(?:neural\s+)?networks?\b',
            r'\b(?:natural\s+)?language\s+processing\b',
            r'\b(?:deep\s+)?learning\b'
        ]
        
        phrases = []
        for pattern in noun_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                phrase = match.group(0).strip()
                if phrase.lower() not in [p.lower() for p in phrases]:
                    phrases.append(phrase)
        
        return phrases
    
    def extract_keywords(self, text: str, num_keywords: int = 20) -> List[Dict]:
        """Extract keywords using Helsinki NER + noun phrases"""
        try:
            print("🔍 Helsinki: Extracting entities and phrases...")
            
            # Get NER entities
            entities = self.extract_entities(text)
            
            # Get noun phrases
            noun_phrases = self.extract_noun_phrases(text)
            
            # Combine results
            keywords = []
            
            # Add entities
            for entity in entities[:num_keywords // 2]:
                keywords.append({
                    'keyword': entity['text'],
                    'source': f"NER-{entity['label']}",
                    'confidence': entity['score'],
                    'frequency': entity['count']
                })
            
            # Add noun phrases
            text_lower = text.lower()
            for phrase in noun_phrases[:num_keywords // 2]:
                freq = text_lower.count(phrase.lower())
                keywords.append({
                    'keyword': phrase,
                    'source': 'NounPhrase',
                    'confidence': 0.8,
                    'frequency': freq
                })
            
            # Remove duplicates
            seen = set()
            unique_keywords = []
            for kw in keywords:
                kw_lower = kw['keyword'].lower()
                if kw_lower not in seen:
                    unique_keywords.append(kw)
                    seen.add(kw_lower)
            
            # Sort by confidence and frequency
            unique_keywords.sort(
                key=lambda x: (x['confidence'], x['frequency']),
                reverse=True
            )
            
            print(f"✓ Helsinki extraction complete\n")
            
            return unique_keywords[:num_keywords]
        
        except Exception as e:
            print(f"❌ Helsinki extraction error: {e}")
            return []
    
    def get_extractor_info(self) -> Dict:
        """Get information about this extractor"""
        return {
            'name': 'Helsinki',
            'type': 'Named Entity Recognition',
            'model': 'xlm-roberta-large-finetuned-conll03-english',
            'description': 'Uses Helsinki NLP NER model with noun phrase extraction'
        }

"""
SpaCy-based Keyword Extractor
Uses pure SpaCy NLP for keyword extraction
"""

import re
from typing import List, Dict
import spacy
from collections import Counter


class SpacyKeywordExtractor:
    """Extract keywords using SpaCy NLP"""
    
    def __init__(self, model_name: str = "en_core_web_sm"):
        """Initialize SpaCy extractor"""
        print(f"Loading SpaCy model: {model_name}...")
        
        try:
            self.nlp = spacy.load(model_name)
        except OSError:
            print(f"  SpaCy model not found. Installing {model_name}...")
            import subprocess
            subprocess.run(["python", "-m", "spacy", "download", model_name], check=False)
            self.nlp = spacy.load(model_name)
        
        print(f"✓ SpaCy model loaded\n")
    
    def extract_from_pos_tags(self, doc) -> List[str]:
        """Extract keywords based on POS tags"""
        keywords = []
        
        # Extract nouns and adjective-noun combinations
        for token in doc:
            # Nouns, proper nouns
            if token.pos_ in ['NOUN', 'PROPN'] and len(token.text) > 2:
                keywords.append(token.text)
            
            # Adjective + noun combinations
            if token.pos_ == 'ADJ' and token.nbor() and token.nbor().pos_ == 'NOUN':
                combined = f"{token.text} {token.nbor().text}"
                if combined not in keywords:
                    keywords.append(combined)
        
        return keywords
    
    def extract_noun_chunks(self, doc) -> List[str]:
        """Extract noun chunks as keywords"""
        chunks = []
        for chunk in doc.noun_chunks:
            text = chunk.text.strip()
            if len(text) > 2:
                chunks.append(text)
        return chunks
    
    def extract_entities(self, doc) -> List[str]:
        """Extract named entities as keywords"""
        entities = []
        for ent in doc.ents:
            if len(ent.text) > 2:
                entities.append(ent.text)
        return entities
    
    def extract_keywords(self, text: str, num_keywords: int = 20) -> List[Dict]:
        """Extract keywords using SpaCy"""
        try:
            print("🔍 SpaCy: Processing document with NLP pipeline...")
            
            # Process text
            doc = self.nlp(text[:1000000])  # Limit to prevent memory issues
            
            # Extract keywords from different sources
            print("   Extracting entities...")
            entities = self.extract_entities(doc)
            
            print("   Extracting noun chunks...")
            chunks = self.extract_noun_chunks(doc)
            
            print("   Extracting POS tags...")
            pos_keywords = self.extract_from_pos_tags(doc)
            
            # Combine and deduplicate
            all_keywords = entities + chunks + pos_keywords
            
            # Create frequency counter
            text_lower = text.lower()
            keyword_freq = {}
            
            for kw in all_keywords:
                kw_lower = kw.lower()
                if kw_lower not in keyword_freq:
                    freq = text_lower.count(kw_lower)
                    keyword_freq[kw_lower] = {
                        'keyword': kw,
                        'frequency': freq,
                        'length': len(kw),
                        'is_entity': kw in entities,
                        'is_chunk': kw in chunks
                    }
            
            # Score keywords
            keywords = []
            for kw_data in keyword_freq.values():
                # Frequency score
                freq_score = min(kw_data['frequency'] / 10.0, 1.0)
                
                # Length score (longer = more specific)
                length_score = min(kw_data['length'] / 20.0, 1.0)
                
                # Type score (entities and chunks are important)
                type_score = 1.0 if (kw_data['is_entity'] or kw_data['is_chunk']) else 0.7
                
                # Combined score
                combined = (freq_score * 0.4) + (length_score * 0.3) + (type_score * 0.3)
                
                keywords.append({
                    'keyword': kw_data['keyword'],
                    'frequency': kw_data['frequency'],
                    'length': kw_data['length'],
                    'is_entity': kw_data['is_entity'],
                    'is_chunk': kw_data['is_chunk'],
                    'score': combined
                })
            
            # Sort by score
            keywords.sort(key=lambda x: x['score'], reverse=True)
            
            print(f"✓ SpaCy extraction complete (found {len(keywords)} unique keywords)\n")
            
            return keywords[:num_keywords]
        
        except Exception as e:
            print(f"❌ SpaCy extraction error: {e}")
            return []
    
    def extract_verb_phrases(self, text: str) -> List[str]:
        """Extract verb phrases for action-oriented keywords"""
        doc = self.nlp(text[:100000])
        verb_phrases = []
        
        for token in doc:
            if token.pos_ == 'VERB':
                # Get verb and its object
                children = list(token.children)
                phrase = token.text
                
                for child in children:
                    if child.dep_ in ['dobj', 'obj']:
                        phrase = f"{token.text} {child.text}"
                
                if phrase not in verb_phrases and len(phrase) > 2:
                    verb_phrases.append(phrase)
        
        return verb_phrases
    
    def extract_keywords_with_verbs(self, text: str, num_keywords: int = 20) -> List[Dict]:
        """Extract keywords including verb phrases"""
        # Get standard keywords
        keywords = self.extract_keywords(text, num_keywords)
        
        # Get verb phrases
        verb_phrases = self.extract_verb_phrases(text)
        
        # Combine and deduplicate
        all_kws = keywords + [
            {'keyword': vp, 'frequency': text.lower().count(vp.lower()), 'is_verb_phrase': True}
            for vp in verb_phrases
        ]
        
        # Remove duplicates
        seen = set()
        unique_kws = []
        for kw in all_kws:
            kw_lower = kw['keyword'].lower()
            if kw_lower not in seen:
                unique_kws.append(kw)
                seen.add(kw_lower)
        
        return unique_kws[:num_keywords]
    
    def get_extractor_info(self) -> Dict:
        """Get information about this extractor"""
        return {
            'name': 'SpaCy',
            'type': 'Statistical NLP',
            'model': 'en_core_web_sm',
            'description': 'Uses SpaCy for NER, noun chunks, POS tagging, and dependency parsing'
        }

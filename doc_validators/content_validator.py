"""
Content Validator - Validate document content for quality and genuineness
"""

import re
from typing import Dict, List
from collections import Counter


class ContentValidator:
    """Validate document content quality and authenticity"""
    
    def __init__(self):
        """Initialize content validator"""
        self.min_content_length = 100
        self.spam_keywords = {
            'click', 'buy', 'limited', 'offer', 'urgent', 'exclusive',
            'spam', 'scam', 'fake', 'xxx', 'yyy', 'zzz'
        }
    
    def validate_content(self, text: str) -> Dict:
        """Validate document content"""
        results = {
            'valid': True,
            'errors': [],
            'warnings': [],
            'metrics': {}
        }
        
        # Check content length
        self._check_content_length(text, results)
        
        # Check content quality
        self._check_content_quality(text, results)
        
        # Check for spam patterns
        self._check_spam_patterns(text, results)
        
        # Check language consistency
        self._check_language_consistency(text, results)
        
        # Overall validity
        results['valid'] = len(results['errors']) == 0
        
        return results
    
    def _check_content_length(self, text: str, results: Dict):
        """Check if content has minimum length"""
        length = len(text)
        
        if length < self.min_content_length:
            results['errors'].append(f'Content too short ({length} chars, minimum {self.min_content_length})')
        
        results['metrics']['content_length'] = length
    
    def _check_content_quality(self, text: str, results: Dict):
        """Check content quality metrics"""
        lines = text.split('\n')
        non_empty_lines = [l for l in lines if l.strip()]
        words = text.split()
        sentences = re.split(r'[.!?]+', text)
        
        results['metrics']['lines'] = len(non_empty_lines)
        results['metrics']['words'] = len(words)
        results['metrics']['sentences'] = len(sentences)
        
        # Check average sentence length
        if sentences and len(words) > 0:
            avg_sentence_length = len(words) / len(sentences)
            
            if avg_sentence_length < 3:
                results['warnings'].append('Very short sentences detected')
            
            results['metrics']['avg_sentence_length'] = avg_sentence_length
        
        # Check paragraph structure
        paragraphs = [p for p in text.split('\n\n') if p.strip()]
        results['metrics']['paragraphs'] = len(paragraphs)
        
        if len(paragraphs) < 2:
            results['warnings'].append('Document lacks proper paragraph structure')
    
    def _check_spam_patterns(self, text: str, results: Dict):
        """Check for spam and suspicious patterns"""
        text_lower = text.lower()
        spam_count = 0
        detected_spam = []
        
        for spam_word in self.spam_keywords:
            if spam_word in text_lower:
                count = text_lower.count(spam_word)
                spam_count += count
                detected_spam.append(f"{spam_word}({count})")
        
        if spam_count > 10:
            results['errors'].append(f'High spam indicator detected ({spam_count} occurrences)')
            results['spam_keywords'] = detected_spam
        elif spam_count > 0:
            results['warnings'].append(f'Some spam keywords detected: {", ".join(detected_spam)}')
        
        results['metrics']['spam_score'] = min(spam_count / 100, 1.0)
    
    def _check_language_consistency(self, text: str, results: Dict):
        """Check for language consistency"""
        # Check for excessive special characters
        special_chars = sum(1 for c in text if not c.isalnum() and not c.isspace())
        special_ratio = special_chars / len(text) if text else 0
        
        if special_ratio > 0.5:
            results['warnings'].append('High ratio of special characters')
        
        results['metrics']['special_char_ratio'] = special_ratio
        
        # Check for mixed character sets
        non_ascii = sum(1 for c in text if ord(c) > 127)
        non_ascii_ratio = non_ascii / len(text) if text else 0
        
        results['metrics']['non_ascii_ratio'] = non_ascii_ratio
        
        # Check readability
        avg_word_length = sum(len(word) for word in text.split()) / len(text.split()) if text.split() else 0
        results['metrics']['avg_word_length'] = avg_word_length
        
        if avg_word_length > 15:
            results['warnings'].append('Very long words detected - may indicate technical content')
    
    def detect_plagiarism_indicators(self, text: str, reference_texts: List[str]) -> Dict:
        """Detect plagiarism indicators"""
        results = {
            'original_text': text,
            'matches': [],
            'similarity_scores': []
        }
        
        # Simple overlap detection
        text_words = set(text.lower().split())
        
        for i, ref_text in enumerate(reference_texts):
            ref_words = set(ref_text.lower().split())
            
            # Calculate Jaccard similarity
            intersection = len(text_words & ref_words)
            union = len(text_words | ref_words)
            
            if union > 0:
                similarity = intersection / union
                results['similarity_scores'].append(similarity)
                
                if similarity > 0.8:
                    results['matches'].append({
                        'reference_index': i,
                        'similarity': similarity,
                        'status': 'CRITICAL'
                    })
                elif similarity > 0.5:
                    results['matches'].append({
                        'reference_index': i,
                        'similarity': similarity,
                        'status': 'WARNING'
                    })
        
        results['average_similarity'] = sum(results['similarity_scores']) / len(results['similarity_scores']) if results['similarity_scores'] else 0
        
        return results
    
    def check_content_diversity(self, text: str) -> Dict:
        """Check diversity of content"""
        words = text.lower().split()
        word_freq = Counter(words)
        
        unique_words = len(word_freq)
        total_words = len(words)
        
        diversity_score = unique_words / total_words if total_words > 0 else 0
        
        # Get most common words
        most_common = word_freq.most_common(10)
        
        # Check if too repetitive
        top_word_freq = most_common[0][1] if most_common else 0
        top_word_ratio = top_word_freq / total_words if total_words > 0 else 0
        
        return {
            'unique_words': unique_words,
            'total_words': total_words,
            'diversity_score': diversity_score,
            'most_common_words': most_common,
            'repetition_risk': 'HIGH' if top_word_ratio > 0.3 else 'MEDIUM' if top_word_ratio > 0.15 else 'LOW'
        }
    
    def validate_keyword_density(self, text: str, keywords: List[str]) -> Dict:
        """Validate keyword density in text"""
        text_lower = text.lower()
        total_words = len(text.split())
        
        density_analysis = {
            'keywords': [],
            'average_density': 0,
            'density_warning': False
        }
        
        total_density = 0
        
        for keyword in keywords:
            keyword_lower = keyword.lower()
            count = text_lower.count(keyword_lower)
            density = (count / total_words * 100) if total_words > 0 else 0
            
            density_analysis['keywords'].append({
                'keyword': keyword,
                'count': count,
                'density_percent': density,
                'normal': density <= 3  # Normal keyword density is 1-3%
            })
            
            total_density += density
            
            if density > 5:  # High density warning
                density_analysis['density_warning'] = True
        
        if keywords:
            density_analysis['average_density'] = total_density / len(keywords)
        
        return density_analysis
    
    def get_content_health_score(self, text: str, keywords: List[str] = None) -> Dict:
        """Calculate overall content health score"""
        score = 1.0
        issues = []
        
        # Length check
        if len(text) < self.min_content_length:
            score -= 0.3
            issues.append('Too short')
        
        # Quality check
        quality = self._check_content_quality(text, {})
        if not quality:
            score -= 0.2
            issues.append('Poor quality')
        
        # Spam check
        spam_check = self._check_spam_patterns(text, {})
        if spam_check.get('spam_score', 0) > 0.3:
            score -= 0.2
            issues.append('Spam patterns detected')
        
        # Diversity check
        diversity = self.check_content_diversity(text)
        if diversity['diversity_score'] < 0.3:
            score -= 0.1
            issues.append('Low content diversity')
        
        return {
            'health_score': max(score, 0),
            'is_healthy': score >= 0.7,
            'issues': issues,
            'recommendations': self._get_recommendations(issues)
        }
    
    def _get_recommendations(self, issues: List[str]) -> List[str]:
        """Get recommendations based on issues found"""
        recommendations = []
        
        if 'Too short' in issues:
            recommendations.append('Add more content to the document')
        
        if 'Poor quality' in issues:
            recommendations.append('Improve document structure and formatting')
        
        if 'Spam patterns detected' in issues:
            recommendations.append('Remove promotional/spam keywords')
        
        if 'Low content diversity' in issues:
            recommendations.append('Use more varied vocabulary')
        
        return recommendations

"""
Genuineness Checker - Verify document authenticity through keyword matching
"""

from typing import List, Dict, Tuple
from database.keyword_database import KeywordDatabase


class GenuinessChecker:
    """Check document genuineness by verifying extracted keywords"""
    
    def __init__(self, db: KeywordDatabase):
        """Initialize checker with database"""
        self.db = db
    
    def check_keyword_legitimacy(self, keyword: str) -> Dict:
        """Check if a keyword exists in database"""
        kw_info = self.db.get_keyword(keyword)
        
        if not kw_info:
            return {
                'keyword': keyword,
                'found': False,
                'legitimacy_score': 0.0,
                'confidence': 'UNKNOWN'
            }
        
        sources = self.db.get_keyword_sources(kw_info['id'])
        frequency = kw_info['frequency']
        genuineness = kw_info['genuineness_score']
        
        # Determine confidence level
        if frequency >= 5 and genuineness >= 0.8:
            confidence = 'HIGH'
            legitimacy_score = min(genuineness + 0.1, 1.0)
        elif frequency >= 2 and genuineness >= 0.5:
            confidence = 'MEDIUM'
            legitimacy_score = genuineness
        else:
            confidence = 'LOW'
            legitimacy_score = max(genuineness - 0.2, 0.0)
        
        return {
            'keyword': keyword,
            'found': True,
            'legitimacy_score': legitimacy_score,
            'confidence': confidence,
            'frequency': frequency,
            'genuineness_score': genuineness,
            'sources': sources
        }
    
    def check_document_keywords(self, keywords: List[Dict]) -> Dict:
        """Check all keywords from extracted document"""
        results = {
            'total_keywords': len(keywords),
            'legitimate_keywords': 0,
            'suspicious_keywords': 0,
            'unknown_keywords': 0,
            'average_legitimacy': 0.0,
            'document_genuineness': 0.0,
            'keyword_results': [],
            'risk_level': 'UNKNOWN'
        }
        
        legitimacy_scores = []
        
        for kw_data in keywords:
            keyword = kw_data.get('keyword', '')
            result = self.check_keyword_legitimacy(keyword)
            
            # Categorize
            if not result['found']:
                results['unknown_keywords'] += 1
                result['category'] = 'UNKNOWN'
            elif result['legitimacy_score'] >= 0.7:
                results['legitimate_keywords'] += 1
                result['category'] = 'LEGITIMATE'
            else:
                results['suspicious_keywords'] += 1
                result['category'] = 'SUSPICIOUS'
            
            results['keyword_results'].append(result)
            legitimacy_scores.append(result['legitimacy_score'])
        
        # Calculate overall scores
        if legitimacy_scores:
            results['average_legitimacy'] = sum(legitimacy_scores) / len(legitimacy_scores)
        
        # Calculate document genuineness
        if results['total_keywords'] > 0:
            legitimate_ratio = results['legitimate_keywords'] / results['total_keywords']
            unknown_ratio = results['unknown_keywords'] / results['total_keywords']
            
            # Genuine documents typically have high legitimate keyword ratio
            results['document_genuineness'] = (
                legitimate_ratio * 0.6 + 
                (1 - unknown_ratio) * 0.4
            )
        
        # Determine risk level
        if results['document_genuineness'] >= 0.8:
            results['risk_level'] = 'LOW'
        elif results['document_genuineness'] >= 0.6:
            results['risk_level'] = 'MEDIUM'
        elif results['document_genuineness'] >= 0.4:
            results['risk_level'] = 'HIGH'
        else:
            results['risk_level'] = 'CRITICAL'
        
        return results
    
    def compare_keyword_signatures(self, keywords1: List[str], keywords2: List[str]) -> Dict:
        """Compare keyword signatures between documents"""
        set1 = set(kw.lower() for kw in keywords1)
        set2 = set(kw.lower() for kw in keywords2)
        
        common = set1.intersection(set2)
        unique_to_1 = set1 - set2
        unique_to_2 = set2 - set1
        
        # Calculate similarity
        all_keywords = set1.union(set2)
        if all_keywords:
            similarity = len(common) / len(all_keywords)
        else:
            similarity = 0.0
        
        return {
            'common_keywords': list(common),
            'unique_to_doc1': list(unique_to_1),
            'unique_to_doc2': list(unique_to_2),
            'similarity_score': similarity,
            'match_confidence': 'HIGH' if similarity > 0.7 else 'MEDIUM' if similarity > 0.4 else 'LOW'
        }
    
    def detect_anomalies(self, keywords: List[Dict]) -> Dict:
        """Detect suspicious patterns in keywords"""
        anomalies = {
            'suspicious_patterns': [],
            'outliers': [],
            'anomaly_score': 0.0
        }
        
        # Check for suspicious patterns
        suspicious_keywords = [
            'fake', 'fake', 'spam', 'scam', 'fraud', 'phishing',
            'dummy', 'test', 'xxx', 'yyy', 'zzz'
        ]
        
        for kw_data in keywords:
            keyword = kw_data.get('keyword', '').lower()
            
            for suspicious in suspicious_keywords:
                if suspicious in keyword:
                    anomalies['suspicious_patterns'].append({
                        'keyword': kw_data['keyword'],
                        'pattern': suspicious
                    })
        
        # Check for unusual keyword scores
        scores = [kw.get('score', 0.5) for kw in keywords]
        if scores:
            mean_score = sum(scores) / len(scores)
            
            for i, kw_data in enumerate(keywords):
                score = scores[i]
                if score < mean_score * 0.3:  # Very low outlier
                    anomalies['outliers'].append({
                        'keyword': kw_data['keyword'],
                        'score': score,
                        'deviation': mean_score - score
                    })
        
        # Calculate anomaly score
        anomaly_count = len(anomalies['suspicious_patterns']) + len(anomalies['outliers'])
        if keywords:
            anomalies['anomaly_score'] = min(anomaly_count / len(keywords), 1.0)
        
        return anomalies
    
    def generate_genuineness_report(self, document_name: str, 
                                   keywords: List[Dict], 
                                   anomalies: Dict = None) -> Dict:
        """Generate comprehensive genuineness report"""
        
        # Check all keywords
        keyword_check = self.check_document_keywords(keywords)
        
        # Detect anomalies if not provided
        if anomalies is None:
            anomalies = self.detect_anomalies(keywords)
        
        # Calculate final genuineness score
        base_score = keyword_check['document_genuineness']
        anomaly_penalty = anomalies['anomaly_score'] * 0.2
        final_score = max(base_score - anomaly_penalty, 0.0)
        
        return {
            'document_name': document_name,
            'genuineness_score': final_score,
            'risk_level': keyword_check['risk_level'],
            'summary': {
                'total_keywords': keyword_check['total_keywords'],
                'legitimate': keyword_check['legitimate_keywords'],
                'suspicious': keyword_check['suspicious_keywords'],
                'unknown': keyword_check['unknown_keywords'],
                'anomalies_detected': len(anomalies['suspicious_patterns']) + len(anomalies['outliers'])
            },
            'keyword_analysis': keyword_check,
            'anomaly_detection': anomalies,
            'recommendation': self._get_recommendation(final_score, keyword_check['risk_level']),
            'confidence': self._get_confidence_level(len(keywords), keyword_check['legitimate_keywords'])
        }
    
    def _get_recommendation(self, score: float, risk_level: str) -> str:
        """Get recommendation based on scores"""
        if score >= 0.85 and risk_level == 'LOW':
            return '✓ Document appears genuine and safe to process'
        elif score >= 0.7 and risk_level in ['LOW', 'MEDIUM']:
            return '⚠ Document is likely genuine but review recommended'
        elif score >= 0.5:
            return '⚠ Document authenticity uncertain - manual review needed'
        else:
            return '✗ Document appears suspicious - do not trust without verification'
    
    def _get_confidence_level(self, total_kw: int, legitimate_kw: int) -> str:
        """Get confidence level in assessment"""
        if total_kw < 5:
            return 'LOW - Too few keywords for reliable assessment'
        elif total_kw < 20:
            return 'MEDIUM - Limited keywords for full assessment'
        else:
            return 'HIGH - Sufficient keywords for reliable assessment'

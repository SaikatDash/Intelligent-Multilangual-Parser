"""
Utility functions for Streamlit frontend
"""

import requests
import pandas as pd
from typing import Dict, List, Optional, Tuple
from datetime import datetime


class APIClient:
    """Client for communicating with the FastAPI backend"""
    
    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url
        self.timeout = 300  # 5 minutes for file uploads
    
    def check_health(self) -> bool:
        """Check if API is healthy"""
        try:
            response = requests.get(f"{self.base_url}/api/health", timeout=5)
            return response.status_code == 200
        except:
            return False
    
    def process_document(self, file_data: bytes, filename: str, num_keywords: int = 20) -> Optional[Dict]:
        """Process a document"""
        try:
            files = {"file": (filename, file_data)}
            params = {"num_keywords": num_keywords}
            
            response = requests.post(
                f"{self.base_url}/api/documents/process",
                files=files,
                params=params,
                timeout=self.timeout
            )
            
            if response.status_code == 200:
                return response.json()
            else:
                return None
        except Exception as e:
            print(f"Error processing document: {str(e)}")
            return None
    
    def get_keywords(self, skip: int = 0, limit: int = 50, search: Optional[str] = None) -> Optional[Dict]:
        """Get keywords from database"""
        try:
            params = {"skip": skip, "limit": limit}
            if search:
                params["search"] = search
            
            response = requests.get(
                f"{self.base_url}/api/keywords",
                params=params,
                timeout=5
            )
            
            if response.status_code == 200:
                return response.json()
            else:
                return None
        except Exception as e:
            print(f"Error getting keywords: {str(e)}")
            return None
    
    def search_keywords(self, pattern: str, limit: int = 50) -> Optional[Dict]:
        """Search keywords"""
        try:
            response = requests.get(
                f"{self.base_url}/api/keywords/search",
                params={"pattern": pattern, "limit": limit},
                timeout=5
            )
            
            if response.status_code == 200:
                return response.json()
            else:
                return None
        except Exception as e:
            print(f"Error searching keywords: {str(e)}")
            return None
    
    def create_keyword(self, keyword: str, frequency: int = 1, genuineness_score: float = 0.5) -> Optional[Dict]:
        """Create a new keyword"""
        try:
            response = requests.post(
                f"{self.base_url}/api/keywords",
                json={
                    "keyword": keyword,
                    "frequency": frequency,
                    "genuineness_score": genuineness_score
                },
                timeout=5
            )
            
            if response.status_code == 200:
                return response.json()
            else:
                return None
        except Exception as e:
            print(f"Error creating keyword: {str(e)}")
            return None
    
    def delete_keyword(self, keyword_id: int) -> bool:
        """Delete a keyword"""
        try:
            response = requests.delete(
                f"{self.base_url}/api/keywords/{keyword_id}",
                timeout=5
            )
            return response.status_code == 200
        except Exception as e:
            print(f"Error deleting keyword: {str(e)}")
            return False
    
    def get_stats(self) -> Optional[Dict]:
        """Get database statistics"""
        try:
            response = requests.get(
                f"{self.base_url}/api/keywords/stats",
                timeout=5
            )
            
            if response.status_code == 200:
                return response.json()
            else:
                return None
        except Exception as e:
            print(f"Error getting stats: {str(e)}")
            return None
    
    def validate_file(self, file_data: bytes, filename: str) -> Optional[Dict]:
        """Validate a file"""
        try:
            files = {"file": (filename, file_data)}
            
            response = requests.post(
                f"{self.base_url}/api/validate/file",
                files=files,
                timeout=30
            )
            
            if response.status_code == 200:
                return response.json()
            else:
                return None
        except Exception as e:
            print(f"Error validating file: {str(e)}")
            return None
    
    def validate_content(self, text: str) -> Optional[Dict]:
        """Validate content"""
        try:
            response = requests.post(
                f"{self.base_url}/api/validate/content",
                params={"text": text},
                timeout=10
            )
            
            if response.status_code == 200:
                return response.json()
            else:
                return None
        except Exception as e:
            print(f"Error validating content: {str(e)}")
            return None
    
    def ask_question(self, question: str) -> Optional[Dict]:
        """Ask Q&A system a question"""
        try:
            response = requests.post(
                f"{self.base_url}/api/qa/question",
                params={"question": question},
                timeout=30
            )
            
            if response.status_code == 200:
                return response.json()
            else:
                return None
        except Exception as e:
            print(f"Error asking question: {str(e)}")
            return None
    
    def get_document_guidance(self, doc_type: str) -> Optional[Dict]:
        """Get guidance for a document type"""
        try:
            response = requests.get(
                f"{self.base_url}/api/qa/guidance/{doc_type}",
                timeout=10
            )
            
            if response.status_code == 200:
                return response.json()
            else:
                return None
        except Exception as e:
            print(f"Error getting document guidance: {str(e)}")
            return None


def format_risk_level(risk_level: str) -> Tuple[str, str]:
    """
    Format risk level for display
    Returns: (color, emoji)
    """
    risk_map = {
        "LOW": ("green", "✅"),
        "MEDIUM": ("orange", "⚠️"),
        "HIGH": ("red", "🔴"),
        "CRITICAL": ("darkred", "🛑"),
    }
    return risk_map.get(risk_level, ("gray", "❓"))


def keywords_to_dataframe(keywords: List[Dict]) -> pd.DataFrame:
    """Convert keywords list to DataFrame"""
    if not keywords:
        return pd.DataFrame()
    
    return pd.DataFrame(keywords)


def format_bytes(bytes_size: float) -> str:
    """Format bytes to human-readable format"""
    for unit in ['B', 'KB', 'MB', 'GB']:
        if bytes_size < 1024.0:
            return f"{bytes_size:.2f} {unit}"
        bytes_size /= 1024.0
    return f"{bytes_size:.2f} TB"


def format_timestamp(timestamp: str) -> str:
    """Format ISO timestamp to readable format"""
    try:
        dt = datetime.fromisoformat(timestamp)
        return dt.strftime("%Y-%m-%d %H:%M:%S")
    except:
        return timestamp


def get_risk_color(score: float) -> str:
    """Get color based on genuineness score"""
    if score >= 0.85:
        return "green"
    elif score >= 0.60:
        return "orange"
    elif score >= 0.40:
        return "red"
    else:
        return "darkred"

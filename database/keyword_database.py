"""
Keyword Database - SQLite-based keyword storage and lookup
"""

import sqlite3
import os
from typing import List, Dict, Tuple
from datetime import datetime


class KeywordDatabase:
    """SQLite database for storing and querying keywords"""
    
    def __init__(self, db_path: str = "keywords.db"):
        """Initialize database"""
        self.db_path = db_path
        self.conn = None
        self.cursor = None
        self.init_db()
    
    def init_db(self):
        """Initialize database schema"""
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.cursor = self.conn.cursor()
        
        # Create tables
        self.cursor.execute('''
            CREATE TABLE IF NOT EXISTS keywords (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                keyword TEXT UNIQUE NOT NULL,
                keyword_lower TEXT NOT NULL,
                frequency INTEGER DEFAULT 0,
                genuineness_score REAL DEFAULT 0.5,
                source TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        self.cursor.execute('''
            CREATE TABLE IF NOT EXISTS keyword_sources (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                keyword_id INTEGER,
                extractor_name TEXT,
                score REAL,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (keyword_id) REFERENCES keywords(id)
            )
        ''')
        
        self.cursor.execute('''
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_name TEXT NOT NULL,
                doc_hash TEXT UNIQUE,
                keywords_found INTEGER DEFAULT 0,
                total_keywords INTEGER DEFAULT 0,
                genuineness_score REAL DEFAULT 0.5,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        self.cursor.execute('''
            CREATE TABLE IF NOT EXISTS document_keywords (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id INTEGER,
                keyword_id INTEGER,
                frequency INTEGER,
                combined_score REAL,
                FOREIGN KEY (document_id) REFERENCES documents(id),
                FOREIGN KEY (keyword_id) REFERENCES keywords(id)
            )
        ''')
        
        self.conn.commit()
        print(f"✓ Database initialized: {self.db_path}\n")
    
    def insert_keyword(self, keyword: str, frequency: int = 1, 
                      genuineness_score: float = 0.5, source: str = None) -> int:
        """Insert or update keyword"""
        keyword_lower = keyword.lower()
        
        try:
            self.cursor.execute('''
                INSERT INTO keywords (keyword, keyword_lower, frequency, genuineness_score, source)
                VALUES (?, ?, ?, ?, ?)
            ''', (keyword, keyword_lower, frequency, genuineness_score, source))
            
            self.conn.commit()
            return self.cursor.lastrowid
        
        except sqlite3.IntegrityError:
            # Update existing keyword
            self.cursor.execute('''
                UPDATE keywords 
                SET frequency = frequency + ?,
                    genuineness_score = MAX(genuineness_score, ?),
                    updated_at = CURRENT_TIMESTAMP
                WHERE keyword_lower = ?
            ''', (frequency, genuineness_score, keyword_lower))
            
            self.conn.commit()
            
            # Get ID
            self.cursor.execute('SELECT id FROM keywords WHERE keyword_lower = ?', (keyword_lower,))
            return self.cursor.fetchone()[0]
    
    def insert_keyword_source(self, keyword_id: int, extractor_name: str, score: float):
        """Record keyword source and score"""
        self.cursor.execute('''
            INSERT INTO keyword_sources (keyword_id, extractor_name, score)
            VALUES (?, ?, ?)
        ''', (keyword_id, extractor_name, score))
        
        self.conn.commit()
    
    def get_keyword(self, keyword: str) -> Dict:
        """Get keyword information"""
        keyword_lower = keyword.lower()
        
        self.cursor.execute('''
            SELECT id, keyword, frequency, genuineness_score
            FROM keywords WHERE keyword_lower = ?
        ''', (keyword_lower,))
        
        row = self.cursor.fetchone()
        
        if row:
            return {
                'id': row[0],
                'keyword': row[1],
                'frequency': row[2],
                'genuineness_score': row[3]
            }
        
        return None
    
    def get_keyword_sources(self, keyword_id: int) -> List[Dict]:
        """Get all sources for a keyword"""
        self.cursor.execute('''
            SELECT extractor_name, score, timestamp
            FROM keyword_sources
            WHERE keyword_id = ?
            ORDER BY timestamp DESC
        ''', (keyword_id,))
        
        return [
            {
                'extractor': row[0],
                'score': row[1],
                'timestamp': row[2]
            }
            for row in self.cursor.fetchall()
        ]
    
    def search_keywords(self, pattern: str, limit: int = 20) -> List[Dict]:
        """Search keywords by pattern"""
        pattern_lower = pattern.lower()
        
        self.cursor.execute('''
            SELECT id, keyword, frequency, genuineness_score
            FROM keywords
            WHERE keyword_lower LIKE ?
            ORDER BY frequency DESC
            LIMIT ?
        ''', (f"%{pattern_lower}%", limit))
        
        return [
            {
                'id': row[0],
                'keyword': row[1],
                'frequency': row[2],
                'genuineness_score': row[3]
            }
            for row in self.cursor.fetchall()
        ]
    
    def batch_insert_keywords(self, keywords: List[Dict]):
        """Insert multiple keywords"""
        count = 0
        
        for kw in keywords:
            try:
                keyword_id = self.insert_keyword(
                    keyword=kw['keyword'],
                    frequency=kw.get('frequency', 1),
                    genuineness_score=kw.get('genuineness_score', 0.5),
                    source=kw.get('source', None)
                )
                
                # Record source
                if 'extractor' in kw:
                    self.insert_keyword_source(
                        keyword_id,
                        kw['extractor'],
                        kw.get('score', 0.5)
                    )
                
                count += 1
            
            except Exception as e:
                print(f"Error inserting keyword '{kw['keyword']}': {e}")
        
        return count
    
    def get_top_keywords(self, limit: int = 50, min_genuineness: float = 0.0) -> List[Dict]:
        """Get top keywords by frequency"""
        self.cursor.execute('''
            SELECT id, keyword, frequency, genuineness_score
            FROM keywords
            WHERE genuineness_score >= ?
            ORDER BY frequency DESC, genuineness_score DESC
            LIMIT ?
        ''', (min_genuineness, limit))
        
        return [
            {
                'id': row[0],
                'keyword': row[1],
                'frequency': row[2],
                'genuineness_score': row[3]
            }
            for row in self.cursor.fetchall()
        ]
    
    def update_genuineness_score(self, keyword_id: int, score: float):
        """Update genuineness score for a keyword"""
        self.cursor.execute('''
            UPDATE keywords
            SET genuineness_score = ?,
                updated_at = CURRENT_TIMESTAMP
            WHERE id = ?
        ''', (score, keyword_id))
        
        self.conn.commit()
    
    def insert_document(self, doc_name: str, doc_hash: str) -> int:
        """Insert document record"""
        try:
            self.cursor.execute('''
                INSERT INTO documents (doc_name, doc_hash)
                VALUES (?, ?)
            ''', (doc_name, doc_hash))
            
            self.conn.commit()
            return self.cursor.lastrowid
        
        except sqlite3.IntegrityError:
            self.cursor.execute('SELECT id FROM documents WHERE doc_hash = ?', (doc_hash,))
            return self.cursor.fetchone()[0]
    
    def add_document_keyword(self, document_id: int, keyword_id: int, 
                            frequency: int, combined_score: float):
        """Link keyword to document"""
        self.cursor.execute('''
            INSERT INTO document_keywords (document_id, keyword_id, frequency, combined_score)
            VALUES (?, ?, ?, ?)
        ''', (document_id, keyword_id, frequency, combined_score))
        
        self.conn.commit()
    
    def get_document_keywords(self, document_id: int) -> List[Dict]:
        """Get all keywords for a document"""
        self.cursor.execute('''
            SELECT k.keyword, dk.frequency, dk.combined_score
            FROM document_keywords dk
            JOIN keywords k ON dk.keyword_id = k.id
            WHERE dk.document_id = ?
            ORDER BY dk.combined_score DESC
        ''', (document_id,))
        
        return [
            {
                'keyword': row[0],
                'frequency': row[1],
                'score': row[2]
            }
            for row in self.cursor.fetchall()
        ]
    
    def close(self):
        """Close database connection"""
        if self.conn:
            self.conn.close()
    
    def get_stats(self) -> Dict:
        """Get database statistics"""
        self.cursor.execute('SELECT COUNT(*) FROM keywords')
        total_keywords = self.cursor.fetchone()[0]
        
        self.cursor.execute('SELECT COUNT(*) FROM documents')
        total_documents = self.cursor.fetchone()[0]
        
        self.cursor.execute('SELECT AVG(genuineness_score) FROM keywords')
        avg_genuineness = self.cursor.fetchone()[0] or 0
        
        return {
            'total_keywords': total_keywords,
            'total_documents': total_documents,
            'average_genuineness': avg_genuineness
        }

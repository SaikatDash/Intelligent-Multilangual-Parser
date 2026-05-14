"""
File Validator - Check document file formats, signatures, and integrity
"""

import os
import hashlib
from typing import Dict, Tuple
import mimetypes


class FileValidator:
    """Validate document files"""
    
    # File signatures (magic bytes)
    FILE_SIGNATURES = {
        b'\x25\x50\x44\x46': ('pdf', 'application/pdf'),
        b'\x50\x4B\x03\x04': ('docx', 'application/vnd.openxmlformats-officedocument.wordprocessingml.document'),
        b'\x50\x4B\x03\x04': ('xlsx', 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'),
        b'\xFF\xD8\xFF': ('jpg', 'image/jpeg'),
        b'\x89\x50\x4E\x47': ('png', 'image/png'),
        b'\x47\x49\x46': ('gif', 'image/gif'),
        b'\xFF\xFB': ('mp3', 'audio/mpeg'),
        b'\x49\x44\x33': ('mp3', 'audio/mpeg'),
    }
    
    ALLOWED_FORMATS = {
        'pdf', 'docx', 'doc', 'txt', 'rtf', 'odt',
        'jpg', 'jpeg', 'png', 'gif', 'bmp', 'tiff',
        'xlsx', 'xls', 'csv'
    }
    
    MAX_FILE_SIZE = 100 * 1024 * 1024  # 100MB
    
    def __init__(self):
        """Initialize validator"""
        self.validation_results = []
    
    def validate_file(self, file_path: str) -> Dict:
        """Validate a file comprehensively"""
        results = {
            'file_path': file_path,
            'valid': True,
            'errors': [],
            'warnings': [],
            'file_info': {}
        }
        
        # Check file exists
        if not os.path.exists(file_path):
            results['valid'] = False
            results['errors'].append('File does not exist')
            return results
        
        # Check is file
        if not os.path.isfile(file_path):
            results['valid'] = False
            results['errors'].append('Path is not a file')
            return results
        
        # Get file info
        file_info = self._get_file_info(file_path)
        results['file_info'] = file_info
        
        # Validate size
        size_valid = self._validate_file_size(file_path, results)
        
        # Validate extension
        ext_valid = self._validate_extension(file_path, results)
        
        # Validate signature
        sig_valid = self._validate_signature(file_path, results)
        
        # Validate readability
        read_valid = self._validate_readability(file_path, results)
        
        # Overall validity
        results['valid'] = size_valid and ext_valid and sig_valid and read_valid
        
        return results
    
    def _get_file_info(self, file_path: str) -> Dict:
        """Get file information"""
        stat = os.stat(file_path)
        _, ext = os.path.splitext(file_path)
        
        return {
            'name': os.path.basename(file_path),
            'extension': ext.lower().strip('.'),
            'size_bytes': stat.st_size,
            'size_mb': stat.st_size / (1024 * 1024),
            'created': stat.st_ctime,
            'modified': stat.st_mtime,
            'mime_type': mimetypes.guess_type(file_path)[0] or 'unknown'
        }
    
    def _validate_file_size(self, file_path: str, results: Dict) -> bool:
        """Validate file size"""
        file_size = os.path.getsize(file_path)
        
        if file_size == 0:
            results['errors'].append('File is empty')
            return False
        
        if file_size > self.MAX_FILE_SIZE:
            results['errors'].append(f'File exceeds maximum size of {self.MAX_FILE_SIZE / (1024 * 1024):.1f}MB')
            return False
        
        if file_size < 100:  # Too small
            results['warnings'].append('File is very small (< 100 bytes) - may be incomplete')
        
        return True
    
    def _validate_extension(self, file_path: str, results: Dict) -> bool:
        """Validate file extension"""
        _, ext = os.path.splitext(file_path)
        ext = ext.lower().strip('.')
        
        if not ext:
            results['errors'].append('File has no extension')
            return False
        
        if ext not in self.ALLOWED_FORMATS:
            results['errors'].append(f"Extension '.{ext}' not in allowed formats")
            return False
        
        return True
    
    def _validate_signature(self, file_path: str, results: Dict) -> bool:
        """Validate file signature (magic bytes)"""
        try:
            with open(file_path, 'rb') as f:
                header = f.read(4)
            
            # Check for known signatures
            for sig, (fmt, mime) in self.FILE_SIGNATURES.items():
                if header.startswith(sig):
                    results['file_info']['detected_format'] = fmt
                    return True
            
            # If no signature found, check extension matching
            _, ext = os.path.splitext(file_path)
            ext = ext.lower().strip('.')
            
            # Text files may not have signature
            if ext in ['txt', 'csv', 'rtf']:
                return True
            
            results['warnings'].append('Could not verify file signature')
            return True  # Warning, not error
        
        except Exception as e:
            results['errors'].append(f'Could not read file signature: {e}')
            return False
    
    def _validate_readability(self, file_path: str, results: Dict) -> bool:
        """Validate file is readable"""
        try:
            with open(file_path, 'rb') as f:
                f.read(1024)  # Read first 1KB
            return True
        except Exception as e:
            results['errors'].append(f'File not readable: {e}')
            return False
    
    def get_file_hash(self, file_path: str, algorithm: str = 'sha256') -> str:
        """Calculate file hash"""
        hash_obj = hashlib.new(algorithm)
        
        with open(file_path, 'rb') as f:
            for chunk in iter(lambda: f.read(4096), b''):
                hash_obj.update(chunk)
        
        return hash_obj.hexdigest()
    
    def validate_file_encoding(self, file_path: str) -> Dict:
        """Validate file text encoding"""
        encodings = ['utf-8', 'latin-1', 'cp1252', 'ascii']
        
        for encoding in encodings:
            try:
                with open(file_path, 'r', encoding=encoding) as f:
                    f.read(10000)
                
                return {
                    'file': file_path,
                    'encoding': encoding,
                    'valid': True
                }
            except (UnicodeDecodeError, LookupError):
                continue
        
        return {
            'file': file_path,
            'encoding': 'unknown',
            'valid': False
        }
    
    def get_file_statistics(self, file_path: str) -> Dict:
        """Get file statistics"""
        try:
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()
            
            lines = content.split('\n')
            words = content.split()
            chars = len(content)
            
            return {
                'file': file_path,
                'total_characters': chars,
                'total_words': len(words),
                'total_lines': len(lines),
                'average_word_length': sum(len(w) for w in words) / len(words) if words else 0,
                'unique_words': len(set(w.lower() for w in words))
            }
        
        except Exception as e:
            return {
                'file': file_path,
                'error': str(e)
            }

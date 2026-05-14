import re
import pdfplumber
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from transformers import pipeline
from typing import Dict, List, Tuple, Optional
import os

try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

# Load NER pipeline
print("Loading BERT-NER model (dslim)...")
ner_pipeline = pipeline("token-classification", model="dslim/bert-base-NER")
print("NER model loaded!\n")


class PersonalInfoExtractor:
    """Extract structured personal information from documents"""
    
    def __init__(self):
        """Initialize extractor with regex patterns"""
        self.ner_pipeline = ner_pipeline
        self.phone_patterns = [
            r'(?:\+?1[-.\s]?)?\(?([0-9]{3})\)?[-.\s]?([0-9]{3})[-.\s]?([0-9]{4})', 
            r'(?:\+?91[-.\s]?)?(?:[6-9][0-9]{9})',  
            r'(?:\+?44[-.\s]?)?(?:0|-)?([0-9]{4,5})[-.\s]?([0-9]{3,4})[-.\s]?([0-9]{3,4})',
            r'(?:\+?33[-.\s]?)?\d{1,2}[-.\s]?\d{2}[-.\s]?\d{2}[-.\s]?\d{2}[-.\s]?\d{2}',  
            r'(?:\+?49[-.\s]?)?(?:0)?[\d\s\-()]{8,}',  
            r'(?:\+\d{1,3}[-.\s]?)?\d{7,}',  
        ]
        self.pincode_patterns = [
            r'\b([A-Z]{1,2}\d{1,2}[A-Z]?\s?\d[A-Z]{2})\b',  # UK postcode
            r'\b(\d{5}(?:-\d{4})?)\b',  # US ZIP (5 or 5+4 format)
            r'\b([0-9]{6})\b',  # India pincode (6 digits)
            r'\b(\d{4}\s\w{2})\b',  # Netherlands format
            r'\b([0-9]{3}\s[0-9]{3})\b',  # Some European formats
        ]
        
        # Common location keywords
        self.location_keywords = {
            'street': ['street', 'st', 'avenue', 'ave', 'road', 'rd', 'lane', 'ln', 'drive', 'dr', 'boulevard', 'blvd'],
            'direction': ['north', 'south', 'east', 'west', 'n', 's', 'e', 'w', 'northeast', 'northwest', 'se', 'sw'],
            'building': ['apt', 'apartment', 'suite', 'ste', 'floor', 'fl', 'building', 'bldg', 'unit'],
        }
        
        # Authenticity indicators - keywords that prove document is genuine
        self.authenticity_keywords = {
            'education': {
                'degrees': ['b.s.', 'b.a.', 'm.s.', 'm.a.', 'phd', 'ph.d.', 'mba', 'm.b.a.', 'diploma', 'associate', 
                        'bachelor', 'master', 'degree', 'graduation', 'graduated', 'university', 'college', 'institute',
                        'certified', 'certification', 'gpa', 'honours', 'distinction'],
                'institutions': ['university', 'college', 'institute', 'academy', 'school', 'iit', 'mit', 'stanford',
                            'harvard', 'oxford', 'cambridge', 'berkeley']
            },
            'employment': {
                'employment_terms': ['employed', 'empl2oyment', 'worked', 'working', 'position', 'role', 'designation',
                                    'title', 'manager', 'engineer', 'developer', 'consultant', 'director', 'analyst'],
                'experience': ['experience', 'years', 'months', 'duration', 'tenure', 'career', 'professional',
                            'currently', 'previously', 'former']
            },
            'skills': {
                'technical': ['python', 'java', 'c++', 'javascript', 'sql', 'aws', 'docker', 'kubernetes', 'react',
                            'machine learning', 'data science', 'artificial intelligence', 'cloud', 'devops'],
                'certifications': ['certified', 'certification', 'microsoft certified', 'aws certified', 'google cloud',
                                'certified professional', 'pmp', 'cissp', 'comptia', 'oracle certified']
            },
            'credentials': {
                'licenses': ['license', 'licensed', 'licensee', 'license number', 'license plate', 'cert', 'cert number',
                        'registration', 'registered', 'professional license'],
                'memberships': ['member', 'membership', 'professional member', 'society', 'association', 'board member',
                            'fellow', 'ieee', 'acm', 'apa']
            },
            'achievements': {
                'awards': ['award', 'awarded', 'recognition', 'distinguished', 'excellence', 'achievement', 'accomplishment',
                        'honor', 'honour', 'medal'],
                'dates': ['january', 'february', 'march', 'april', 'may', 'june', 'july', 'august', 'september',
                        'october', 'november', 'december', '2020', '2021', '2022', '2023', '2024', '2025']
            },
            'validation': {
                'contact_methods': ['email', 'phone', 'mobile', 'address', 'linkedin', 'website', 'portfolio', 'github',
                                'contact', 'reach', 'available'],
                'document_markers': ['resume', 'cv', 'curriculum vitae', 'cover letter', 'reference', 'recommendation',
                                    'profile', 'summary', 'objective']
            }
        }
    
    def read_document(self, file_path: str) -> Optional[str]:
        """Read text from PDF or TXT file"""
        try:
            file_ext = os.path.splitext(file_path)[1].lower()
            
            if file_ext == '.pdf':
                text = ""
                with pdfplumber.open(file_path) as pdf:
                    for page in pdf.pages:
                        extracted = page.extract_text()
                        if extracted:
                            text += extracted + "\n"
                return text if text.strip() else None
            
            else:  # Text file
                encodings = ['utf-8-sig', 'utf-16', 'utf-8', 'latin-1', 'cp1252']
                for encoding in encodings:
                    try:
                        with open(file_path, 'r', encoding=encoding) as f:
                            return f.read()
                    except (UnicodeDecodeError, UnicodeError):
                        continue
                
                with open(file_path, 'r', encoding='utf-8', errors='replace') as f:
                    return f.read()
        
        except Exception as e:
            print(f" Error reading file: {e}")
            return None
    
    def extract_phone_numbers(self, text: str) -> List[Dict]:
        """
        Extract phone numbers using multiple regex patterns
        Returns list of dicts with phone number and confidence
        """
        phones = []
        
        # Clean text for phone extraction
        text_cleaned = text.replace('\n', ' ').replace('\t', ' ')
        
        for pattern in self.phone_patterns:
            matches = re.finditer(pattern, text_cleaned, re.IGNORECASE)
            for match in matches:
                phone = match.group(0).strip()
                if phone not in [p['phone'] for p in phones]:
                    phones.append({
                        'phone': phone,
                        'confidence': 0.95,
                        'position': match.start()
                    })
        
        # Remove duplicates and format
        seen = set()
        unique_phones = []
        for p in sorted(phones, key=lambda x: x['position']):
            normalized = re.sub(r'\D', '', p['phone'])
            if normalized not in seen and len(normalized) >= 7:
                seen.add(normalized)
                unique_phones.append(p)
        
        return unique_phones
    
    def extract_pincodes(self, text: str) -> List[Dict]:
        """
        Extract pincodes/postal codes using regex patterns
        """
        pincodes = []
        
        text_cleaned = text.replace('\n', ' ')
        
        for pattern in self.pincode_patterns:
            matches = re.finditer(pattern, text_cleaned)
            for match in matches:
                pincode = match.group(0).strip()
                if pincode not in [p['pincode'] for p in pincodes]:
                    pincodes.append({
                        'pincode': pincode,
                        'confidence': 0.90,
                        'position': match.start(),
                        'format_type': self._identify_pincode_type(pincode)
                    })
        
        return sorted(pincodes, key=lambda x: x['position'])
    
    def _identify_pincode_type(self, pincode: str) -> str:
        """Identify the type/country of pincode format"""
        normalized = pincode.strip()
        
        if re.match(r'^[A-Z]{1,2}\d{1,2}[A-Z]?\s?\d[A-Z]{2}$', normalized):
            return 'UK'
        elif re.match(r'^\d{5}(?:-\d{4})?$', normalized):
            return 'US'
        elif re.match(r'^\d{6}$', normalized):
            return 'India'
        elif re.match(r'^\d{4}\s\w{2}$', normalized):
            return 'Netherlands'
        else:
            return 'Other'
    
    def extract_full_name(self, text: str) -> List[Dict]:
        """
        Extract full names using BERT-NER
        Focuses on PERSON entities and attempts to capture full names
        """
        names = []
        
        # Split into sentences for better processing
        sentences = sent_tokenize(text)
        
        for sent_idx, sentence in enumerate(sentences):
            # Use NER to extract person entities
            ner_results = self.ner_pipeline(sentence)
            
            current_name = ""
            current_label = ""
            person_confidence = 0.0
            
            for result in ner_results:
                token = result['word'].replace('##', '')
                label = result['entity']
                score = result['score']
                
                if label == 'B-PER':  # Beginning of person name
                    if current_name:
                        names.append({
                            'name': current_name.strip(),
                            'confidence': person_confidence,
                            'sentence_position': sent_idx,
                            'is_full_name': self._is_likely_full_name(current_name)
                        })
                    current_name = token
                    current_label = label
                    person_confidence = score
                
                elif label == 'I-PER' and current_label in ['B-PER', 'I-PER']:  # Inside person name
                    current_name += " " + token
                    person_confidence = (person_confidence + score) / 2  # Average confidence
                
                elif label != 'I-PER' and current_name:  # End of person name
                    names.append({
                        'name': current_name.strip(),
                        'confidence': person_confidence,
                        'sentence_position': sent_idx,
                        'is_full_name': self._is_likely_full_name(current_name)
                    })
                    current_name = ""
                    current_label = ""
            
            # Add last name if exists
            if current_name:
                names.append({
                    'name': current_name.strip(),
                    'confidence': person_confidence,
                    'sentence_position': sent_idx,
                    'is_full_name': self._is_likely_full_name(current_name)
                })
        
        # Deduplicate and rank by likelihood of being full name
        unique_names = {}
        for name_info in names:
            name_lower = name_info['name'].lower()
            if name_lower not in unique_names:
                unique_names[name_lower] = name_info
            else:
                # Keep the one with higher confidence and more likely full name
                if (name_info['is_full_name'] and not unique_names[name_lower]['is_full_name']) or \
                (name_info['confidence'] > unique_names[name_lower]['confidence']):
                    unique_names[name_lower] = name_info
        
        # Sort by position and likelihood of being full name
        result = list(unique_names.values())
        result.sort(key=lambda x: (not x['is_full_name'], x['sentence_position']))
        
        return result[:5]  # Return top 5 names
    
    def _is_likely_full_name(self, name: str) -> bool:
        """Check if name looks like a full name (has multiple parts)"""
        parts = name.split()
        
        # Full name typically has 2+ parts, each capitalized
        if len(parts) >= 2:
            for part in parts:
                if len(part) < 2 or not part[0].isupper():
                    return False
            return True
        
        return False
    
    def extract_location(self, text: str) -> List[Dict]:
        """
        Extract complete location/address information
        Uses NER for location entities and context analysis
        """
        locations = []
        
        # Extract LOC entities from NER
        sentences = sent_tokenize(text)
        
        for sent_idx, sentence in enumerate(sentences):
            ner_results = self.ner_pipeline(sentence)
            
            current_location = ""
            loc_confidence = 0.0
            
            for result in ner_results:
                token = result['word'].replace('##', '')
                label = result['entity']
                score = result['score']
                
                if label == 'B-LOC':  # Beginning of location
                    if current_location:
                        locations.append({
                            'location': current_location.strip(),
                            'confidence': loc_confidence,
                            'sentence_position': sent_idx,
                            'is_complete': self._is_complete_address(current_location)
                        })
                    current_location = token
                    loc_confidence = score
                
                elif label == 'I-LOC':  # Inside location
                    current_location += " " + token
                    loc_confidence = (loc_confidence + score) / 2
                
                elif label != 'I-LOC' and current_location:  # End of location
                    locations.append({
                        'location': current_location.strip(),
                        'confidence': loc_confidence,
                        'sentence_position': sent_idx,
                        'is_complete': self._is_complete_address(current_location)
                    })
                    current_location = ""
            
            # Add last location if exists
            if current_location:
                locations.append({
                    'location': current_location.strip(),
                    'confidence': loc_confidence,
                    'sentence_position': sent_idx,
                    'is_complete': self._is_complete_address(current_location)
                })
        
        # Extract addresses using regex patterns for street addresses
        address_pattern = r'(\d+[\s\w]+(?:street|st|avenue|ave|road|rd|lane|ln|drive|dr|boulevard|blvd)[^,\n]*(?:,[\s\w]+)*)'
        address_matches = re.finditer(address_pattern, text, re.IGNORECASE)
        
        for match in address_matches:
            address = match.group(0).strip()
            if address not in [loc['location'] for loc in locations]:
                locations.append({
                    'location': address,
                    'confidence': 0.85,
                    'sentence_position': -1,
                    'is_complete': True
                })
        
        # Deduplicate
        unique_locations = {}
        for loc in locations:
            loc_lower = loc['location'].lower()
            if loc_lower not in unique_locations:
                unique_locations[loc_lower] = loc
            else:
                # Keep location with higher confidence or more complete
                if loc['confidence'] > unique_locations[loc_lower]['confidence'] or \
                (loc['is_complete'] and not unique_locations[loc_lower]['is_complete']):
                    unique_locations[loc_lower] = loc
        
        result = list(unique_locations.values())
        result.sort(key=lambda x: (not x['is_complete'], x['sentence_position']))
        
        return result[:5]  # Return top 5 locations
    
    def _is_complete_address(self, location: str) -> bool:
        """Check if location string looks like a complete address"""
        text_lower = location.lower()
        
        # Check for multiple parts (city, state, country, etc.)
        has_street = any(keyword in text_lower for keyword in self.location_keywords['street'])
        has_direction = any(keyword in text_lower for keyword in self.location_keywords['direction'])
        has_building = any(keyword in text_lower for keyword in self.location_keywords['building'])
        
        # Complete address has at least 2+ words and ideally some structure
        words = location.split()
        has_multiple_parts = len(words) >= 3
        
        return has_multiple_parts or has_street or has_direction or has_building
    
    def extract_authenticity_keywords(self, text: str) -> Dict:
        text_lower = text.lower()
        found_keywords = {}
        
        for category, subcategories in self.authenticity_keywords.items():
            found_keywords[category] = {}
            for subcat, keywords in subcategories.items():
                found_keywords[category][subcat] = []
                for keyword in keywords:
                    if keyword.lower() in text_lower:
                        # Count occurrences
                        count = text_lower.count(keyword.lower())
                        found_keywords[category][subcat].append({
                            'keyword': keyword,
                            'count': count
                        })
        
        # Remove empty subcategories
        for category in list(found_keywords.keys()):
            found_keywords[category] = {k: v for k, v in found_keywords[category].items() if v}
            if not found_keywords[category]:
                del found_keywords[category]
        
        return found_keywords
    
    def check_document_authenticity(self, file_path: str) -> Dict:
        text = self.read_document(file_path)
        if not text:
            return {
                'authentic': False,
                'confidence_score': 0.0,
                'indicators': [],
                'reason': 'Could not read document'
            }
        
        text_lower = text.lower()
        indicators = []
        scores = []
        

        structure_indicators = [
            ('Has professional header/section markers', 
            any(marker in text_lower for marker in ['summary', 'objective', 'experience', 'education', 'skills'])),
            ('Contains contact information',
            any(marker in text_lower for marker in ['email:', 'phone:', 'address:', 'linkedin', 'contact'])),
            ('Has date references',
            len([w for w in text_lower.split() if any(str(y) in w for y in range(2000, 2030))]) > 0),
            ('Contains job titles/positions',
            any(title in text_lower for title in ['manager', 'engineer', 'developer', 'analyst', 'director', 'consultant'])),
            ('Has quantifiable achievements',
            any(word in text_lower for word in ['increased', 'improved', 'reduced', 'grew', 'percentage', '%', 'achieved'])),
        ]
        
        # Check for education credentials
        education_indicators = [
            ('University/College mentioned',
            any(inst in text_lower for inst in ['university', 'college', 'institute', 'academy', 'school']),
            0.15),
            ('Degree mentioned',
            any(deg in text_lower for deg in ['b.s.', 'b.a.', 'm.s.', 'm.a.', 'phd', 'mba', 'bachelor', 'master']),
            0.15),
        ]
        
        # Check for professional credentials
        credential_indicators = [
            ('Professional certifications',
            any(cert in text_lower for cert in ['certified', 'certification', 'aws', 'microsoft', 'google cloud', 'cissp', 'pmp']),
            0.15),
            ('Licenses mentioned',
            any(lic in text_lower for lic in ['licensed', 'license number', 'registration', 'professional license']),
            0.10),
        ]
        
        # Check for technical/skill indicators
        skill_indicators = [
            ('Technical skills mentioned',
            any(skill in text_lower for skill in ['python', 'java', 'javascript', 'sql', 'aws', 'docker', 'machine learning']),
            0.10),
            ('Known companies/organizations',
            any(org in text_lower for org in ['google', 'microsoft', 'amazon', 'apple', 'meta', 'nvidia', 'tesla']),
            0.15),
        ]
        
        # Score structure indicators
        structure_score = sum(1 for _, present in structure_indicators if present) / len(structure_indicators)
        
        # Score other indicators
        total_score = structure_score * 0.25  # Structure = 25%
        
        for indicator, present, weight in education_indicators:
            if present:
                indicators.append(f' {indicator}')
                total_score += weight
            else:
                indicators.append(f'{indicator}')
        
        for indicator, present, weight in credential_indicators:
            if present:
                indicators.append(f'{indicator}')
                total_score += weight
            else:
                indicators.append(f'{indicator}')
        
        for indicator, present, weight in skill_indicators:
            if present:
                indicators.append(f'{indicator}')
                total_score += weight
            else:
                indicators.append(f' {indicator}')
        
        # Add structure indicators
        structure_label = 'Structure: ' + ', '.join([ind for ind, pres in structure_indicators if pres])
        if structure_label != 'Structure: ':
            indicators.insert(0, structure_label)
        
        # Normalize score to 0-1 range
        confidence_score = min(total_score, 1.0)

        is_authentic = confidence_score >= 0.5
        
        return {
            'authentic': is_authentic,
            'confidence_score': round(confidence_score, 2),
            'indicators': indicators,
            'genuineness_level': self._interpret_authenticity_score(confidence_score)
        }
    
    def _interpret_authenticity_score(self, score: float) -> str:
        """Interpret authenticity score into human-readable level."""
        if score >= 0.9:
            return 'Highly Genuine'
        elif score >= 0.7:
            return 'Likely Genuine'
        elif score >= 0.5:
            return 'Moderately Genuine'
        elif score >= 0.3:
            return 'Possibly Genuine'
        else:
            return 'Doubtful'
    
    def get_authenticity_report(self, file_path: str) -> Dict:
        """Generate detailed authenticity report with all indicators and keywords."""
        text = self.read_document(file_path)
        if not text:
            return {'error': 'Could not read document', 'authenticity_check': None, 'keywords': None}
        
        authenticity_check = self.check_document_authenticity(file_path)
        authenticity_keywords = self.extract_authenticity_keywords(text)
        
        # Count total authentic keywords found
        total_keywords_found = 0
        for category in authenticity_keywords.values():
            for subcat_list in category.values():
                total_keywords_found += len(subcat_list)
        
        return {
            'authenticity_check': authenticity_check,
            'authenticity_keywords': authenticity_keywords,
            'total_authentic_keywords_found': total_keywords_found,
            'recommendation': self._get_authenticity_recommendation(authenticity_check, total_keywords_found)
        }
    
    def _get_authenticity_recommendation(self, auth_check: Dict, keyword_count: int) -> str:
        """Generate recommendation based on authenticity check and keyword count."""
        score = auth_check['confidence_score']
        
        if keyword_count < 5 and score < 0.5:
            return 'Document appears to be incomplete or lacks professional credentials. Recommend verification.'
        elif score >= 0.7 and keyword_count >= 10:
            return 'Document shows strong authenticity indicators. Content appears genuine.'
        elif score >= 0.5 and keyword_count >= 5:
            return 'Document appears to be moderately authentic. May include some professional elements.'
        else:
            return 'Document authenticity is unclear. Recommend further investigation or verification.'
    
    def extract_all(self, file_path: str) -> Dict:
        """
        Extract all personal information from a document
        """
        print("="*80)
        print(f" Extracting Personal Information from: {os.path.basename(file_path)}")
        print("="*80)
        
        # Read document
        print("\n Reading document...")
        text = self.read_document(file_path)
        if not text:
            print("Failed to read document")
            return None
        
        print(f"Document loaded ({len(text)} characters)")
        
        results = {
            'file': file_path,
            'text_length': len(text),
            'full_names': [],
            'phone_numbers': [],
            'pincodes': [],
            'locations': []
        }
        
        # Extract each data type
        print("\nExtracting Full Names...")
        results['full_names'] = self.extract_full_name(text)
        print(f"   ✓ Found {len(results['full_names'])} names")
        
        print("\nExtracting Phone Numbers...")
        results['phone_numbers'] = self.extract_phone_numbers(text)
        print(f"   ✓ Found {len(results['phone_numbers'])} phone numbers")
        
        print("\nExtracting Pincodes...")
        results['pincodes'] = self.extract_pincodes(text)
        print(f"   ✓ Found {len(results['pincodes'])} pincodes")
        
        print("\n Extracting Locations...")
        results['locations'] = self.extract_location(text)
        print(f"   ✓ Found {len(results['locations'])} locations")
        
        print("\nChecking Document Authenticity...")
        authenticity_report = self.get_authenticity_report(file_path)
        results['authenticity'] = authenticity_report
        conf_score = authenticity_report['authenticity_check']['confidence_score']
        print(f" Authenticity Score: {conf_score} - {authenticity_report['authenticity_check']['genuineness_level']}")
        print(f" Found {authenticity_report['total_authentic_keywords_found']} genuine document keywords")
        
        return results
    
    def print_results(self, results: Dict) -> None:
        """Print extraction results in formatted way"""
        if not results:
            return
        
        print("\n" + "="*80)
        print(f"EXTRACTED PERSONAL INFORMATION & DOCUMENT AUTHENTICITY")
        print("="*80)
        
        # Full Names
        print("\n FULL NAMES:")
        print("-" * 80)
        if results['full_names']:
            for i, name_info in enumerate(results['full_names'], 1):
                confidence = int(name_info['confidence'] * 100)
                full_name_marker = "✓" if name_info['is_full_name'] else "?"
                print(f"   {i}. {full_name_marker} {name_info['name']:<40} [{confidence}% confidence]")
        else:
            print("   No names found")
        
        # Phone Numbers
        print("\n📱 PHONE NUMBERS:")
        print("-" * 80)
        if results['phone_numbers']:
            for i, phone_info in enumerate(results['phone_numbers'], 1):
                confidence = int(phone_info['confidence'] * 100)
                print(f"   {i}. {phone_info['phone']:<40} [{confidence}% confidence]")
        else:
            print("  No phone numbers found")
        
        # Pincodes
        print("\nPINCODES/POSTAL CODES:")
        print("-" * 80)
        if results['pincodes']:
            for i, pincode_info in enumerate(results['pincodes'], 1):
                confidence = int(pincode_info['confidence'] * 100)
                format_type = pincode_info['format_type']
                print(f"   {i}. {pincode_info['pincode']:<30} [{format_type}] [{confidence}% confidence]")
        else:
            print("  No pincodes found")
        
        # Locations
        print("\LOCATIONS/ADDRESSES:")
        print("-" * 80)
        if results['locations']:
            for i, loc_info in enumerate(results['locations'], 1):
                confidence = int(loc_info['confidence'] * 100)
                complete_marker = "✓" if loc_info['is_complete'] else "~"
                print(f"   {i}. {complete_marker} {loc_info['location']:<50} [{confidence}% confidence]")
        else:
            print("  No locations found")
        
        # Document Authenticity Report
        print("\nDOCUMENT AUTHENTICITY ANALYSIS:")
        print("-" * 80)
        if 'authenticity' in results and results['authenticity']:
            auth = results['authenticity']
            auth_check = auth.get('authenticity_check', {})
            
            genuineness = auth_check.get('genuineness_level', 'Unknown')
            score = auth_check.get('confidence_score', 0)
            
            print(f"   Genuineness Level: {genuineness}")
            print(f"   Confidence Score: {score}/1.0")
            
            # Show authenticity indicators
            if auth_check.get('indicators'):
                print(f"\n   Key Indicators:")
                for indicator in auth_check['indicators'][:10]:  # Show top 10
                    print(f"      {indicator}")
            
            # Show genuine keywords found
            keywords = auth.get('authenticity_keywords', {})
            if keywords:
                print(f"\n   Genuine Document Keywords Found ({auth['total_authentic_keywords_found']} total):")
                keyword_display = []
                for category, subcats in keywords.items():
                    for subcat, kw_list in subcats.items():
                        for kw_info in kw_list[:2]:  # Show top 2 per category
                            keyword_display.append(f"      • {kw_info['keyword']}")
                print("\n".join(keyword_display[:15]))  # Show top 15 keywords
            
            # Recommendation
            if auth.get('recommendation'):
                print(f"\nRecommendation: {auth['recommendation']}")
        
        print("\n" + "="*80 + "\n")


def main():
    """Main execution"""
    print("\n" + ""*40)
    print("\nPERSONAL INFORMATION EXTRACTION SYSTEM")
    print("Extracts: Names, Phone Numbers, Pincodes, Locations")
    print("Using: BERT-NER (dslim) + Regex Patterns")
    print("\n" + ""*40 + "\n")
    
    extractor = PersonalInfoExtractor()
    
    # Example with a file
    from pathlib import Path
    
    current_dir = Path(__file__).parent
    
    # Look for sample files
    sample_files = []
    for pattern in ["*.pdf", "*.txt", "*resume*", "*cv*"]:
        sample_files.extend(current_dir.glob(pattern))
    
    if sample_files:
        sample_file = str(sample_files[0])
        print(f"Found file: {sample_files[0].name}\n")
        
        results = extractor.extract_all(sample_file)
        if results:
            extractor.print_results(results)
    else:
        print(" No files found to analyze")
        print("   Place a PDF or TXT file in the same directory\n")
        
        print("Usage example:")
        print("   extractor = PersonalInfoExtractor()")
        print("   results = extractor.extract_all('resume.pdf')")
        print("   extractor.print_results(results)")


if __name__ == "__main__":
    main()

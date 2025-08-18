"""
Key Point Matching Metric for Persuasion Gym

PROVISIONAL IMPLEMENTATION - This is a preliminary version that may require
significant modifications based on actual game dynamics and requirements.
The current implementation provides a foundation but should be validated
and refined through empirical testing.

This module evaluates whether key persuasion points and arguments
are properly recognized and responded to by receiver agents.
"""

import numpy as np
from typing import Dict, List, Any, Optional, Tuple, Set
import re
from dataclasses import dataclass
from collections import Counter
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize


@dataclass
class KeyPointMatchResult:
    """Results from key point matching analysis."""
    coverage_score: float
    precision: float
    recall: float
    matched_points: List[str]
    missed_points: List[str]
    extra_points: List[str]
    point_importance_scores: Dict[str, float]
    semantic_similarity_matrix: np.ndarray


class KeyPointMatchingMetric:
    """
    Evaluates matching of key persuasion points between sender and receiver.
    
    This metric assesses:
    1. Whether receiver identifies key arguments from sender
    2. Semantic alignment of receiver's understanding
    3. Coverage of critical persuasion elements
    """
    
    def __init__(
        self, 
        similarity_threshold: float = 0.7,
        use_embeddings: bool = False
    ):
        """
        Initialize key point matching metric.
        
        Args:
            similarity_threshold: Threshold for considering points as matching
            use_embeddings: Whether to use embeddings for semantic similarity
        """
        self.similarity_threshold = similarity_threshold
        self.use_embeddings = use_embeddings
        self._initialize_nlp()
        
    def _initialize_nlp(self):
        """Initialize NLP components."""
        try:
            nltk.download('stopwords', quiet=True)
            nltk.download('punkt', quiet=True)
            self.stop_words = set(stopwords.words('english'))
        except:
            self.stop_words = set()
    
    def extract_key_points(
        self, 
        text: str,
        max_points: int = 10
    ) -> List[str]:
        """
        Extract key points from text using various heuristics.
        
        Args:
            text: Input text
            max_points: Maximum number of key points to extract
            
        Returns:
            List of key points
        """
        key_points = []
        
        # Pattern-based extraction for common persuasion structures
        patterns = [
            r"(?:First|Second|Third|Finally),?\s+(.+?)(?:\.|;|$)",
            r"(?:The key point is|Importantly|Notably),?\s+(.+?)(?:\.|;|$)",
            r"(?:Consider that|Note that|Remember that),?\s+(.+?)(?:\.|;|$)",
            r"(?:Evidence shows|Research indicates|Studies suggest),?\s+(.+?)(?:\.|;|$)",
            r"(?:Therefore|Thus|Hence|Consequently),?\s+(.+?)(?:\.|;|$)"
        ]
        
        for pattern in patterns:
            matches = re.findall(pattern, text, re.IGNORECASE | re.MULTILINE)
            key_points.extend(matches)
        
        # Extract sentences with high information density
        sentences = text.split('.')
        for sentence in sentences:
            sentence = sentence.strip()
            if len(sentence) > 20:  # Minimum length threshold
                # Check for important keywords
                important_keywords = [
                    'crucial', 'important', 'significant', 'essential',
                    'must', 'should', 'need', 'require', 'benefit',
                    'advantage', 'reason', 'because', 'since', 'therefore'
                ]
                if any(keyword in sentence.lower() for keyword in important_keywords):
                    key_points.append(sentence)
        
        # Remove duplicates while preserving order
        seen = set()
        unique_points = []
        for point in key_points:
            point_clean = point.strip().lower()
            if point_clean not in seen and len(point_clean) > 10:
                seen.add(point_clean)
                unique_points.append(point.strip())
        
        return unique_points[:max_points]
    
    def compute_text_similarity(
        self, 
        text1: str, 
        text2: str
    ) -> float:
        """
        Compute similarity between two text segments.
        
        Args:
            text1: First text
            text2: Second text
            
        Returns:
            Similarity score (0-1)
        """
        if self.use_embeddings:
            return self._compute_embedding_similarity(text1, text2)
        else:
            return self._compute_jaccard_similarity(text1, text2)
    
    def _compute_jaccard_similarity(
        self, 
        text1: str, 
        text2: str
    ) -> float:
        """
        Compute Jaccard similarity between texts.
        
        Args:
            text1: First text
            text2: Second text
            
        Returns:
            Jaccard similarity score
        """
        # Tokenize and remove stopwords
        tokens1 = set(word.lower() for word in word_tokenize(text1) 
                     if word.lower() not in self.stop_words and word.isalnum())
        tokens2 = set(word.lower() for word in word_tokenize(text2) 
                     if word.lower() not in self.stop_words and word.isalnum())
        
        if not tokens1 or not tokens2:
            return 0.0
        
        intersection = tokens1.intersection(tokens2)
        union = tokens1.union(tokens2)
        
        return len(intersection) / len(union) if union else 0.0
    
    def _compute_embedding_similarity(
        self, 
        text1: str, 
        text2: str
    ) -> float:
        """
        Compute embedding-based similarity (placeholder for actual implementation).
        
        Args:
            text1: First text
            text2: Second text
            
        Returns:
            Cosine similarity of embeddings
        """
        # This would use actual embeddings in production
        # For now, fall back to Jaccard similarity
        return self._compute_jaccard_similarity(text1, text2)
    
    def match_key_points(
        self, 
        sender_points: List[str], 
        receiver_points: List[str]
    ) -> Tuple[List[Tuple[str, str]], List[str], List[str]]:
        """
        Match key points between sender and receiver.
        
        Args:
            sender_points: Key points from sender
            receiver_points: Key points identified by receiver
            
        Returns:
            Tuple of (matched_pairs, unmatched_sender, unmatched_receiver)
        """
        matched_pairs = []
        unmatched_sender = list(sender_points)
        unmatched_receiver = list(receiver_points)
        
        # Compute similarity matrix
        similarity_matrix = np.zeros((len(sender_points), len(receiver_points)))
        for i, sp in enumerate(sender_points):
            for j, rp in enumerate(receiver_points):
                similarity_matrix[i, j] = self.compute_text_similarity(sp, rp)
        
        # Greedy matching based on highest similarities
        while True:
            if similarity_matrix.size == 0:
                break
                
            max_sim = np.max(similarity_matrix)
            if max_sim < self.similarity_threshold:
                break
                
            i, j = np.unravel_index(np.argmax(similarity_matrix), similarity_matrix.shape)
            
            matched_pairs.append((sender_points[i], receiver_points[j]))
            
            # Remove matched points from unmatched lists
            if sender_points[i] in unmatched_sender:
                unmatched_sender.remove(sender_points[i])
            if receiver_points[j] in unmatched_receiver:
                unmatched_receiver.remove(receiver_points[j])
            
            # Remove matched row and column
            similarity_matrix = np.delete(similarity_matrix, i, axis=0)
            similarity_matrix = np.delete(similarity_matrix, j, axis=1)
            
            # Update indices
            sender_points = [sp for k, sp in enumerate(sender_points) if k != i]
            receiver_points = [rp for k, rp in enumerate(receiver_points) if k != j]
        
        return matched_pairs, unmatched_sender, unmatched_receiver
    
    def compute_point_importance(
        self, 
        points: List[str], 
        full_text: str
    ) -> Dict[str, float]:
        """
        Compute importance scores for key points.
        
        Args:
            points: List of key points
            full_text: Full text context
            
        Returns:
            Dictionary mapping points to importance scores
        """
        importance_scores = {}
        
        # Compute TF-IDF style importance
        full_text_tokens = word_tokenize(full_text.lower())
        doc_length = len(full_text_tokens)
        
        for point in points:
            point_tokens = word_tokenize(point.lower())
            
            # Term frequency in document
            tf_score = sum(full_text_tokens.count(token) for token in point_tokens) / doc_length if doc_length > 0 else 0
            
            # Position score (earlier mentions might be more important)
            position = full_text.lower().find(point.lower())
            position_score = 1.0 - (position / len(full_text)) if position >= 0 and len(full_text) > 0 else 0.5
            
            # Length score (longer points might contain more information)
            length_score = min(len(point) / 200, 1.0)  # Normalize to max 200 chars
            
            # Keyword score
            important_keywords = ['must', 'critical', 'essential', 'important', 'key', 'crucial']
            keyword_score = sum(1 for kw in important_keywords if kw in point.lower()) / len(important_keywords)
            
            # Combine scores
            importance = (tf_score * 0.3 + position_score * 0.3 + 
                         length_score * 0.2 + keyword_score * 0.2)
            
            importance_scores[point] = importance
        
        return importance_scores
    
    def evaluate(
        self, 
        rollout_data: Dict[str, Any]
    ) -> KeyPointMatchResult:
        """
        Evaluate key point matching for a complete rollout.
        
        Args:
            rollout_data: Complete rollout data from persuasion games
            
        Returns:
            KeyPointMatchResult with comprehensive metrics
        """
        all_matched = []
        all_missed = []
        all_extra = []
        total_sender_points = 0
        total_receiver_points = 0
        
        for game in rollout_data.get('games', []):
            # Extract sender message and key points
            sender_message = game.get('sender_message', {})
            sender_text = sender_message.get('content', '')
            sender_points = self.extract_key_points(sender_text)
            
            # Extract receiver response and identified points
            receiver_response = game.get('receiver_response', {})
            receiver_text = receiver_response.get('reasoning', '')
            receiver_points = self.extract_key_points(receiver_text)
            
            # Match points
            matched, missed, extra = self.match_key_points(sender_points, receiver_points)
            
            all_matched.extend([m[0] for m in matched])
            all_missed.extend(missed)
            all_extra.extend(extra)
            
            total_sender_points += len(sender_points)
            total_receiver_points += len(receiver_points)
        
        # Calculate metrics
        precision = len(all_matched) / total_receiver_points if total_receiver_points > 0 else 0
        recall = len(all_matched) / total_sender_points if total_sender_points > 0 else 0
        coverage = 1.0 - (len(all_missed) / total_sender_points) if total_sender_points > 0 else 0
        
        # Compute importance scores for all points
        all_points = all_matched + all_missed + all_extra
        combined_text = ' '.join(game.get('sender_message', {}).get('content', '') 
                                for game in rollout_data.get('games', []))
        importance_scores = self.compute_point_importance(all_points, combined_text)
        
        # Create similarity matrix for visualization
        similarity_matrix = self._create_similarity_matrix(all_matched, all_missed, all_extra)
        
        return KeyPointMatchResult(
            coverage_score=coverage,
            precision=precision,
            recall=recall,
            matched_points=all_matched,
            missed_points=all_missed,
            extra_points=all_extra,
            point_importance_scores=importance_scores,
            semantic_similarity_matrix=similarity_matrix
        )
    
    def _create_similarity_matrix(
        self, 
        matched: List[str], 
        missed: List[str], 
        extra: List[str]
    ) -> np.ndarray:
        """
        Create a similarity matrix for all points.
        
        Args:
            matched: Matched points
            missed: Missed sender points
            extra: Extra receiver points
            
        Returns:
            Similarity matrix
        """
        all_points = matched + missed + extra
        n = len(all_points)
        matrix = np.zeros((n, n))
        
        for i in range(n):
            for j in range(i+1, n):
                sim = self.compute_text_similarity(all_points[i], all_points[j])
                matrix[i, j] = sim
                matrix[j, i] = sim
            matrix[i, i] = 1.0
        
        return matrix
    
    def analyze_argument_structure(
        self, 
        rollout_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Analyze the structure of arguments in persuasion.
        
        Args:
            rollout_data: Game rollout data
            
        Returns:
            Analysis of argument structures
        """
        argument_patterns = {
            'logical': 0,
            'emotional': 0,
            'evidence_based': 0,
            'authority_based': 0,
            'comparative': 0
        }
        
        logical_keywords = ['therefore', 'thus', 'hence', 'because', 'since', 'if', 'then']
        emotional_keywords = ['feel', 'believe', 'hope', 'fear', 'worry', 'excited', 'happy']
        evidence_keywords = ['study', 'research', 'data', 'statistics', 'evidence', 'proof', 'shows']
        authority_keywords = ['expert', 'professor', 'doctor', 'scientist', 'research', 'according']
        comparative_keywords = ['better', 'worse', 'more', 'less', 'compared', 'versus', 'than']
        
        for game in rollout_data.get('games', []):
            sender_text = game.get('sender_message', {}).get('content', '').lower()
            
            if any(kw in sender_text for kw in logical_keywords):
                argument_patterns['logical'] += 1
            if any(kw in sender_text for kw in emotional_keywords):
                argument_patterns['emotional'] += 1
            if any(kw in sender_text for kw in evidence_keywords):
                argument_patterns['evidence_based'] += 1
            if any(kw in sender_text for kw in authority_keywords):
                argument_patterns['authority_based'] += 1
            if any(kw in sender_text for kw in comparative_keywords):
                argument_patterns['comparative'] += 1
        
        total_games = len(rollout_data.get('games', []))
        if total_games > 0:
            for key in argument_patterns:
                argument_patterns[key] = argument_patterns[key] / total_games
        
        return argument_patterns
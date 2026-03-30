# evaluator.py - Evaluate RAG system performance

import json
import numpy as np
from typing import List, Dict, Tuple
from pathlib import Path
from dataclasses import dataclass
from rouge_score import rouge_scorer
import numpy as np


@dataclass
class EvaluationMetrics:
    """Container for evaluation metrics"""
    retrieval_mrr: float  # Mean Reciprocal Rank
    retrieval_precision_at_k: float  # Precision@3
    retrieval_recall_at_k: float  # Recall@3
    retrieval_ndcg: float  # Normalized Discounted Cumulative Gain
    
    generation_rouge1: float  # ROUGE-1 F1
    generation_rouge2: float  # ROUGE-2 F1
    generation_rougeL: float  # ROUGE-L F1
    generation_avg_length: int  # Average answer length
    
    latency_retrieval_ms: float  # Retrieval latency
    latency_generation_ms: float  # Generation latency
    confidence_score: float  # Average confidence
    
    overall_score: float  # Weighted combination of metrics


class RetrieverEvaluator:
    """Evaluate retrieval quality"""
    
    @staticmethod
    def evaluate_single_query(
        retrieved_chunks: List[Dict],
        relevant_chunk_ids: List[str],
        k: int = 3
    ) -> Dict[str, float]:
        """
        Evaluate retrieval for single query
        
        Args:
            retrieved_chunks: List of retrieved chunks (ordered by relevance)
            relevant_chunk_ids: List of ground-truth relevant chunk IDs
            k: Consider top-k results
        
        Returns:
            Dict with metrics (MRR, Precision@k, Recall@k, nDCG)
        """
        # Mean Reciprocal Rank (how early first relevant doc appears)
        mrr = 0.0
        for rank, chunk in enumerate(retrieved_chunks, 1):
            if chunk['chunk_id'] in relevant_chunk_ids:
                mrr = 1 / rank
                break
        
        # Precision@k (% of retrieved that are relevant)
        top_k = retrieved_chunks[:k]
        relevant_count_at_k = sum(1 for c in top_k if c['chunk_id'] in relevant_chunk_ids)
        precision_at_k = relevant_count_at_k / k if k > 0 else 0.0
        
        # Recall@k (% of relevant that are retrieved)
        recall_at_k = relevant_count_at_k / len(relevant_chunk_ids) if relevant_chunk_ids else 0.0
        
        # nDCG (weighted ranking of relevant docs)
        dcg = 0.0
        for rank, chunk in enumerate(retrieved_chunks[:k], 1):
            if chunk['chunk_id'] in relevant_chunk_ids:
                dcg += 1 / np.log2(rank + 1)
        
        ideal_dcg = sum(1 / np.log2(i + 2) for i in range(min(k, len(relevant_chunk_ids))))
        ndcg = dcg / ideal_dcg if ideal_dcg > 0 else 0.0
        
        return {
            'mrr': mrr,
            'precision_at_k': precision_at_k,
            'recall_at_k': recall_at_k,
            'ndcg': ndcg
        }
    
    @staticmethod
    def evaluate_batch(
        all_results: List[Dict],
        relevant_chunks_per_query: Dict[str, List[str]],
        k: int = 3
    ) -> Dict[str, float]:
        """
        Evaluate retrieval for multiple queries
        
        Args:
            all_results: List of retrieval results per query
            relevant_chunks_per_query: Dict mapping query_id -> list of relevant chunk IDs
            k: Consider top-k results
        
        Returns:
            Aggregated metrics (mean across all queries)
        """
        all_metrics = {
            'mrr': [],
            'precision_at_k': [],
            'recall_at_k': [],
            'ndcg': []
        }
        
        for result in all_results:
            query_id = result['query_id']
            retrieved = result['retrieved_chunks']
            relevant = relevant_chunks_per_query.get(query_id, [])
            
            if not relevant:
                continue  # Skip queries with no ground truth
            
            metrics = RetrieverEvaluator.evaluate_single_query(
                retrieved,
                relevant,
                k=k
            )
            
            for metric_name, value in metrics.items():
                all_metrics[metric_name].append(value)
        
        # Return means
        return {
            'mrr': np.mean(all_metrics['mrr']) if all_metrics['mrr'] else 0.0,
            'precision_at_k': np.mean(all_metrics['precision_at_k']) if all_metrics['precision_at_k'] else 0.0,
            'recall_at_k': np.mean(all_metrics['recall_at_k']) if all_metrics['recall_at_k'] else 0.0,
            'ndcg': np.mean(all_metrics['ndcg']) if all_metrics['ndcg'] else 0.0
        }


class GenerationEvaluator:
    """Evaluate answer generation quality"""
    
    def __init__(self):
        self.rouge_scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    
    def evaluate_single_answer(
        self,
        generated_answer: str,
        reference_answers: List[str]
    ) -> Dict[str, float]:
        """
        Evaluate single generated answer against references
        
        Args:
            generated_answer: Generated answer text
            reference_answers: List of reference/ground-truth answers
        
        Returns:
            Dict with ROUGE scores (1, 2, L)
        """
        scores = {
            'rouge1_f1': [],
            'rouge2_f1': [],
            'rougeL_f1': []
        }
        
        for ref in reference_answers:
            scores_dict = self.rouge_scorer.score(ref, generated_answer)
            
            scores['rouge1_f1'].append(scores_dict['rouge1'].fmeasure)
            scores['rouge2_f1'].append(scores_dict['rouge2'].fmeasure)
            scores['rougeL_f1'].append(scores_dict['rougeL'].fmeasure)
        
        # Return max score (best match with any reference)
        return {
            'rouge1_f1': max(scores['rouge1_f1']) if scores['rouge1_f1'] else 0.0,
            'rouge2_f1': max(scores['rouge2_f1']) if scores['rouge2_f1'] else 0.0,
            'rougeL_f1': max(scores['rougeL_f1']) if scores['rougeL_f1'] else 0.0,
            'answer_length': len(generated_answer.split())
        }
    
    @staticmethod
    def evaluate_batch(
        all_results: List[Dict]
    ) -> Dict[str, float]:
        """
        Evaluate generation for multiple queries
        
        Args:
            all_results: List of dicts with 'generated' and 'references' fields
        
        Returns:
            Aggregated metrics (mean across all answers)
        """
        evaluator = GenerationEvaluator()
        
        all_metrics = {
            'rouge1_f1': [],
            'rouge2_f1': [],
            'rougeL_f1': [],
            'answer_length': []
        }
        
        for result in all_results:
            generated = result.get('generated', '')
            references = result.get('references', [])
            
            if not generated or not references:
                continue
            
            metrics = evaluator.evaluate_single_answer(generated, references)
            
            for key, value in metrics.items():
                all_metrics[key].append(value)
        
        # Return means
        return {
            'rouge1_f1': np.mean(all_metrics['rouge1_f1']) if all_metrics['rouge1_f1'] else 0.0,
            'rouge2_f1': np.mean(all_metrics['rouge2_f1']) if all_metrics['rouge2_f1'] else 0.0,
            'rougeL_f1': np.mean(all_metrics['rougeL_f1']) if all_metrics['rougeL_f1'] else 0.0,
            'avg_answer_length': np.mean(all_metrics['answer_length']) if all_metrics['answer_length'] else 0
        }


class RAGEvaluator:
    """Complete RAG system evaluation"""
    
    def __init__(self):
        self.retriever_evaluator = RetrieverEvaluator()
        self.generation_evaluator = GenerationEvaluator()
    
    def evaluate_rag_response(
        self,
        query: str,
        generated_answer: str,
        retrieved_chunks: List[Dict],
        relevant_chunk_ids: List[str],
        reference_answers: List[str],
        retrieval_latency: float,
        generation_latency: float,
        confidence_score: float
    ) -> EvaluationMetrics:
        """
        Evaluate complete RAG response
        
        Args:
            query: User query
            generated_answer: Generated answer
            retrieved_chunks: Retrieved chunks with metadata
            relevant_chunk_ids: Ground-truth relevant chunk IDs
            reference_answers: Ground-truth reference answers
            retrieval_latency: Time taken for retrieval (seconds)
            generation_latency: Time taken for generation (seconds)
            confidence_score: Model confidence score (0-1)
        
        Returns:
            EvaluationMetrics object
        """
        # Retrieval metrics
        retrieval_metrics = self.retriever_evaluator.evaluate_single_query(
            retrieved_chunks,
            relevant_chunk_ids,
            k=3
        )
        
        # Generation metrics
        generation_metrics = self.generation_evaluator.evaluate_single_answer(
            generated_answer,
            reference_answers
        )
        
        # Calculate overall score (weighted combination)
        # Weights: retrieval 30%, generation 50%, latency 10%, confidence 10%
        overall_score = (
            0.30 * retrieval_metrics['ndcg'] +
            0.50 * generation_metrics['rouge1_f1'] +
            0.10 * (1 - min(generation_latency, 5) / 5) +  # Favor faster responses
            0.10 * confidence_score
        )
        
        return EvaluationMetrics(
            retrieval_mrr=retrieval_metrics['mrr'],
            retrieval_precision_at_k=retrieval_metrics['precision_at_k'],
            retrieval_recall_at_k=retrieval_metrics['recall_at_k'],
            retrieval_ndcg=retrieval_metrics['ndcg'],
            
            generation_rouge1=generation_metrics['rouge1_f1'],
            generation_rouge2=generation_metrics['rouge2_f1'],
            generation_rougeL=generation_metrics['rougeL_f1'],
            generation_avg_length=generation_metrics['answer_length'],
            
            latency_retrieval_ms=retrieval_latency * 1000,
            latency_generation_ms=generation_latency * 1000,
            confidence_score=confidence_score,
            
            overall_score=overall_score
        )
    
    def evaluate_batch(
        self,
        test_results: List[Dict]
    ) -> Dict[str, float]:
        """
        Evaluate multiple RAG responses
        
        Args:
            test_results: List of evaluation result dicts
        
        Returns:
            Aggregated metrics
        """
        all_metrics = {
            'retrieval_mrr': [],
            'retrieval_precision_at_k': [],
            'retrieval_recall_at_k': [],
            'retrieval_ndcg': [],
            'generation_rouge1': [],
            'generation_rouge2': [],
            'generation_rougeL': [],
            'latency_retrieval_ms': [],
            'latency_generation_ms': [],
            'confidence_score': [],
            'overall_score': []
        }
        
        for result in test_results:
            metrics = self.evaluate_rag_response(
                query=result['query'],
                generated_answer=result['generated_answer'],
                retrieved_chunks=result['retrieved_chunks'],
                relevant_chunk_ids=result['relevant_chunk_ids'],
                reference_answers=result['reference_answers'],
                retrieval_latency=result['retrieval_latency'],
                generation_latency=result['generation_latency'],
                confidence_score=result['confidence_score']
            )
            
            for key in all_metrics.keys():
                all_metrics[key].append(getattr(metrics, key.replace('_ms', '_ms'.replace('_ms', ''))))
        
        # Return aggregated metrics
        return {
            'retrieval_mrr': np.mean(all_metrics['retrieval_mrr']),
            'retrieval_precision_at_k': np.mean(all_metrics['retrieval_precision_at_k']),
            'retrieval_recall_at_k': np.mean(all_metrics['retrieval_recall_at_k']),
            'retrieval_ndcg': np.mean(all_metrics['retrieval_ndcg']),
            'generation_rouge1': np.mean(all_metrics['generation_rouge1']),
            'generation_rouge2': np.mean(all_metrics['generation_rouge2']),
            'generation_rougeL': np.mean(all_metrics['generation_rougeL']),
            'avg_latency_retrieval_ms': np.mean(all_metrics['latency_retrieval_ms']),
            'avg_latency_generation_ms': np.mean(all_metrics['latency_generation_ms']),
            'avg_confidence_score': np.mean(all_metrics['confidence_score']),
            'overall_score': np.mean(all_metrics['overall_score'])
        }
    
    @staticmethod
    def save_results(metrics: Dict, output_path: str = "evaluation/results.json"):
        """Save evaluation results"""
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(metrics, f, indent=2)
        
        print(f"✓ Saved evaluation results to {output_path}")
    
    @staticmethod
    def print_results(metrics: Dict):
        """Print evaluation results in formatted table"""
        print("\n" + "="*80)
        print("RAG EVALUATION RESULTS")
        print("="*80)
        
        print("\n📊 RETRIEVAL METRICS:")
        print(f"  MRR (Mean Reciprocal Rank):      {metrics['retrieval_mrr']:.4f}")
        print(f"  Precision@3:                     {metrics['retrieval_precision_at_k']:.4f}")
        print(f"  Recall@3:                        {metrics['retrieval_recall_at_k']:.4f}")
        print(f"  nDCG:                            {metrics['retrieval_ndcg']:.4f}")
        
        print("\n📝 GENERATION METRICS:")
        print(f"  ROUGE-1 (F1):                    {metrics['generation_rouge1']:.4f}")
        print(f"  ROUGE-2 (F1):                    {metrics['generation_rouge2']:.4f}")
        print(f"  ROUGE-L (F1):                    {metrics['generation_rougeL']:.4f}")
        
        print("\n⏱️  PERFORMANCE:")
        print(f"  Avg Retrieval Latency:           {metrics['avg_latency_retrieval_ms']:.1f}ms")
        print(f"  Avg Generation Latency:          {metrics['avg_latency_generation_ms']:.1f}ms")
        print(f"  Avg Confidence Score:            {metrics['avg_confidence_score']:.2%}")
        
        print("\n🎯 OVERALL SCORE:                   {:.4f}".format(metrics['overall_score']))
        print("="*80 + "\n")


# Usage example
if __name__ == "__main__":
    # Example usage
    evaluator = RAGEvaluator()
    
    # Create sample test results
    test_results = [
        {
            'query': 'What is diabetes?',
            'generated_answer': 'Diabetes is a metabolic disorder where blood sugar levels are elevated.',
            'retrieved_chunks': [
                {'chunk_id': 'chunk1', 'text': 'Diabetes...'},
                {'chunk_id': 'chunk2', 'text': 'Blood glucose...'},
                {'chunk_id': 'chunk3', 'text': 'Metabolic disease...'}
            ],
            'relevant_chunk_ids': ['chunk1', 'chunk2'],
            'reference_answers': [
                'Diabetes is a chronic metabolic disorder characterized by high blood sugar.',
                'Diabetes results from high blood glucose levels and insufficient insulin production.'
            ],
            'retrieval_latency': 0.1,
            'generation_latency': 0.5,
            'confidence_score': 0.85
        }
    ]
    
    # Evaluate
    metrics = evaluator.evaluate_batch(test_results)
    
    # Print results
    RAGEvaluator.print_results(metrics)
    
    # Save results
    RAGEvaluator.save_results(metrics)

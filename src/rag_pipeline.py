# rag_pipeline.py - Complete RAG system orchestration

import json
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional
from dataclasses import dataclass
import os
import sys
import time
import logging

# Fix imports - support both root and src execution
current_dir = Path(__file__).parent
root_dir = current_dir.parent

if str(current_dir) not in sys.path:
    sys.path.insert(0, str(current_dir))
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from embedder import OpenAIEmbedder, HuggingFaceEmbedder
from retriever import FAISSRetriever, RetrievalResult, RetrieverEvaluator

logger = logging.getLogger(__name__)


@dataclass
class RAGResponse:
    """Response from RAG system"""
    query: str
    answer: str
    retrieved_documents: List[RetrievalResult]
    sources: str
    confidence_score: float
    retrieval_latency: float
    generation_latency: float


class LLMGenerator:
    """Generate answers using LLM (OpenAI, Claude, etc.)"""

    def __init__(self, provider: str = "openai", model: str = "gpt-3.5-turbo"):
        """
        Args:
            provider: "openai" or "anthropic"
            model: Model name (e.g., "gpt-3.5-turbo", "claude-3-sonnet")
        """
        self.provider = provider
        self.model = model

        if provider == "openai":
            try:
                from openai import OpenAI
                self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
            except ImportError:
                raise ImportError("Please install openai: pip install openai")

        elif provider == "anthropic":
            try:
                from anthropic import Anthropic
                self.client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
            except ImportError:
                raise ImportError("Please install anthropic: pip install anthropic")

        else:
            raise ValueError(f"Unknown provider: {provider}")

    def generate(
            self,
            system_prompt: str,
            user_message: str,
            temperature: float = 0.3,
            max_tokens: int = 500
    ) -> str:
        """
        Generate response using LLM

        Args:
            system_prompt: System prompt
            user_message: User query/message
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate

        Returns:
            Generated text
        """
        if self.provider == "openai":
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message}
                ],
                temperature=temperature,
                max_tokens=max_tokens
            )
            return response.choices[0].message.content

        elif self.provider == "anthropic":
            response = self.client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                system=system_prompt,
                messages=[
                    {"role": "user", "content": user_message}
                ],
                temperature=temperature
            )
            return response.content[0].text


class RAGPipeline:
    """
    Complete Naive RAG pipeline
    Query -> Embedding -> Retrieval -> Generation -> Response
    """

    def __init__(
            self,
            retriever: FAISSRetriever,
            embedder,  # OpenAIEmbedder or HuggingFaceEmbedder
            generator: LLMGenerator,
            system_prompt: str = None,
            user_prompt_template: str = None
    ):
        """
        Args:
            retriever: Initialized FAISSRetriever
            embedder: Initialized embedder (OpenAI or HuggingFace)
            generator: Initialized LLMGenerator
            system_prompt: System prompt for medical context
            user_prompt_template: Template for user message
        """
        self.retriever = retriever
        self.embedder = embedder
        self.generator = generator

        # Load prompts
        if system_prompt is None:
            self.system_prompt = self._get_default_system_prompt()
        else:
            self.system_prompt = system_prompt

        if user_prompt_template is None:
            self.user_prompt_template = self._get_default_user_prompt()
        else:
            self.user_prompt_template = user_prompt_template

    def _get_default_system_prompt(self) -> str:
        """Default medical system prompt"""
        return """You are a helpful medical information assistant. You provide accurate, 
evidence-based medical information to patients and healthcare professionals.

IMPORTANT GUIDELINES:
1. Always base your answer on the provided medical context
2. Be clear and avoid medical jargon when possible, but use proper terms
3. If information is insufficient, say "I don't have enough information to answer this"
4. Always include a disclaimer that this is for informational purposes only
5. Never provide personal medical advice - recommend consulting healthcare professionals
6. Cite the relevant sources when available

Format your response clearly with:
- Main answer
- Key points (bullet points if multiple)
- Important disclaimers
- When to seek professional help"""

    def _get_default_user_prompt(self) -> str:
        """Default user prompt template"""
        return """Based on the following medical information, please answer the question:

MEDICAL CONTEXT:
{context}

QUESTION: {question}

Please provide a clear, informative answer based on the provided context.
Include a disclaimer at the end."""

    def retrieve_documents(
            self,
            query: str,
            top_k: int = 3,
            min_score: float = 0.0
    ) -> List[RetrievalResult]:
        """
        Retrieve relevant documents for query

        Args:
            query: User query
            top_k: Number of documents to retrieve
            min_score: Minimum relevance score

        Returns:
            List of retrieved documents
        """
        # Embed query
        query_embedding = self.embedder.embed(query)

        # Retrieve
        results = self.retriever.retrieve(query_embedding, top_k=top_k)

        # Filter by score
        filtered_results = [r for r in results if r.score >= min_score]

        return filtered_results if filtered_results else results[:1]  # At least 1 result

    def format_context(self, documents: List[RetrievalResult]) -> str:
        """Format retrieved documents as context"""
        context_parts = []

        for doc in documents:
            source_info = f"[Source: {doc.source}]"
            context_parts.append(f"{source_info}\n{doc.text}")

        return "\n\n---\n\n".join(context_parts)

    def generate_answer(
            self,
            query: str,
            context: str,
            temperature: float = 0.3,
            max_tokens: int = 500
    ) -> str:
        """
        Generate answer using LLM

        Args:
            query: User query
            context: Retrieved context
            temperature: Sampling temperature
            max_tokens: Max tokens

        Returns:
            Generated answer
        """
        user_message = self.user_prompt_template.format(
            context=context,
            question=query
        )

        answer = self.generator.generate(
            system_prompt=self.system_prompt,
            user_message=user_message,
            temperature=temperature,
            max_tokens=max_tokens
        )

        return answer

    def process(
            self,
            query: str,
            top_k: int = 3,
            min_score: float = 0.0,
            temperature: float = 0.3,
            max_tokens: int = 500
    ) -> RAGResponse:
        """
        Complete RAG pipeline execution

        Args:
            query: User query
            top_k: Number of documents to retrieve
            min_score: Minimum relevance score
            temperature: LLM temperature
            max_tokens: Max tokens for generation

        Returns:
            RAGResponse with answer and metadata
        """
        import time

        # Step 1: Retrieve documents
        start_retrieval = time.time()
        retrieved_docs = self.retrieve_documents(query, top_k=top_k, min_score=min_score)
        retrieval_latency = time.time() - start_retrieval

        # Step 2: Format context
        context = self.format_context(retrieved_docs)

        # Step 3: Generate answer
        start_generation = time.time()
        answer = self.generate_answer(
            query,
            context,
            temperature=temperature,
            max_tokens=max_tokens
        )
        generation_latency = time.time() - start_generation

        # Step 4: Format sources
        sources = "\n".join([
            f"- {doc.source} (Relevance: {doc.score:.2%})"
            for doc in retrieved_docs
        ])

        # Step 5: Calculate confidence
        avg_confidence = np.mean([doc.score for doc in retrieved_docs])

        # Create response
        response = RAGResponse(
            query=query,
            answer=answer,
            retrieved_documents=retrieved_docs,
            sources=sources,
            confidence_score=float(avg_confidence),
            retrieval_latency=retrieval_latency,
            generation_latency=generation_latency
        )

        return response

    def process_batch(
            self,
            queries: List[str],
            top_k: int = 3,
            min_score: float = 0.0
    ) -> List[RAGResponse]:
        """Process multiple queries"""
        responses = []

        for query in queries:
            response = self.process(query, top_k=top_k, min_score=min_score)
            responses.append(response)

        return responses


class RAGPipelineBuilder:
    """Builder pattern for easy RAG pipeline construction"""

    def __init__(self):
        self.retriever = None
        self.embedder = None
        self.generator = None
        self.system_prompt = None
        self.user_prompt = None

    def with_retriever(self, retriever: FAISSRetriever) -> 'RAGPipelineBuilder':
        self.retriever = retriever
        return self

    def with_embedder(self, embedder) -> 'RAGPipelineBuilder':
        self.embedder = embedder
        return self

    def with_generator(self, generator: LLMGenerator) -> 'RAGPipelineBuilder':
        self.generator = generator
        return self

    def with_prompts(
            self,
            system_prompt: str = None,
            user_prompt: str = None
    ) -> 'RAGPipelineBuilder':
        self.system_prompt = system_prompt
        self.user_prompt = user_prompt
        return self

    def build(self) -> RAGPipeline:
        """Build RAGPipeline"""
        if not all([self.retriever, self.embedder, self.generator]):
            raise ValueError("Retriever, embedder, and generator must be set")

        return RAGPipeline(
            retriever=self.retriever,
            embedder=self.embedder,
            generator=self.generator,
            system_prompt=self.system_prompt,
            user_prompt_template=self.user_prompt
        )


# Usage example
if __name__ == "__main__":
    import pickle

    # Load components
    print("Loading components...")

    # Load retriever
    retriever = FAISSRetriever.load_index("data/embeddings/faiss_index.pkl")

    # Initialize embedder (use same as was used for indexing)
    try:
        embedder = HuggingFaceEmbedder()
    except ImportError:
        print("Could not load embedder")
        exit(1)

    # Initialize generator
    try:
        generator = LLMGenerator(provider="openai", model="gpt-3.5-turbo")
    except ValueError:
        print("OpenAI API key not found. Using mock generator for demo.")


        class MockGenerator:
            def generate(self, system_prompt, user_message, temperature=0.3, max_tokens=500):
                return "This is a mock response. Please configure OpenAI API key."


        generator = MockGenerator()

    # Build pipeline
    print("Building RAG pipeline...")
    pipeline = RAGPipelineBuilder() \
        .with_retriever(retriever) \
        .with_embedder(embedder) \
        .with_generator(generator) \
        .build()

    # Test queries
    test_queries = [
        "What are the symptoms of diabetes?",
        "How is high blood pressure treated?",
        "What causes heart disease?"
    ]

    print("\n" + "=" * 80)
    print("Testing RAG Pipeline")
    print("=" * 80)

    for query in test_queries:
        print(f"\n📝 Query: {query}")

        response = pipeline.process(query, top_k=3)

        print(f"\n💡 Answer:\n{response.answer}")

        print(f"\n📚 Sources:\n{response.sources}")

        print(f"\n⏱️  Performance:")
        print(f"   Retrieval: {response.retrieval_latency * 1000:.1f}ms")
        print(f"   Generation: {response.generation_latency * 1000:.1f}ms")
        print(f"   Confidence: {response.confidence_score:.2%}")
        print("\n" + "-" * 80)



from sentence_transformers import SentenceTransformer
import numpy as np
from typing import List, Tuple
import PyPDF2


class EmbeddingSimilaritySearch:
    def __init__(self, model_name: str = "intfloat/e5-small-v2"):
        """
        Initialize the embedding model
        
        Args:
            model_name: Hugging Face model identifier
        """
        print(f"Downloading and loading model: {model_name}")
        self.model = SentenceTransformer(model_name)
        print("Model loaded successfully!")
        self.sentences = []
        self.embeddings = None
    
    def extract_text_from_pdf(self, pdf_path: str) -> List[str]:
        """
        Extract text from a PDF file and split into sentences
        
        Args:
            pdf_path: Path to the PDF file
            
        Returns:
            List of sentences extracted from the PDF
        """
        sentences = []
        try:
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                text = ""
                for page in pdf_reader.pages:
                    text += page.extract_text() + "\n"
                
                
                sentences = [s.strip() for s in text.split('.') if s.strip()]
                print(f"Extracted {len(sentences)} sentences from PDF")
        except FileNotFoundError:
            print(f"PDF file not found: {pdf_path}")
            print("Using example sentences instead...")
            sentences = self._get_example_sentences()
        except Exception as e:
            print(f"Error reading PDF: {e}")
            print("Using example sentences instead...")
            sentences = self._get_example_sentences()
        
        return sentences
    
    def _get_example_sentences(self) -> List[str]:
        """Return example sentences if PDF is not available"""
        return [
            "Machine learning is a subset of artificial intelligence that enables computers to learn from data.",
            "Natural language processing helps computers understand and generate human language.",
            "Vector embeddings represent text as numerical vectors in high-dimensional space.",
            "Similarity search finds the most relevant documents or sentences based on semantic meaning.",
            "Transformers are deep learning models that have revolutionized natural language processing."
        ]
    
    def embed_sentences(self, sentences: List[str]):
        """
        Create embeddings for a list of sentences
        
        Args:
            sentences: List of text sentences to embed
        """
        print(f"\nEmbedding {len(sentences)} sentences...")
        #
        prefixed_sentences = [f"passage: {s}" for s in sentences]
        self.embeddings = self.model.encode(prefixed_sentences, show_progress_bar=True)
        self.sentences = sentences
        print(f"Embeddings created! Shape: {self.embeddings.shape}")
    
    def similarity_search(self, query: str, top_k: int = 3) -> List[Tuple[str, float]]:
        """
        Perform similarity search to find most relevant sentences
        
        Args:
            query: Query string to search for
            top_k: Number of top results to return
            
        Returns:
            List of tuples (sentence, similarity_score) sorted by relevance
        """
        if self.embeddings is None or len(self.sentences) == 0:
            raise ValueError("No sentences embedded yet. Call embed_sentences() first.")
        
        # For e5 models, queries need "query: " prefix
        query_embedding = self.model.encode([f"query: {query}"], show_progress_bar=False)
        
        # Calculate cosine similarity
        similarities = np.dot(self.embeddings, query_embedding.T).flatten()
        
        # Get top_k most similar sentences
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        results = [(self.sentences[idx], float(similarities[idx])) for idx in top_indices]
        return results
    
    def print_results(self, query: str, results: List[Tuple[str, float]]):
        """Pretty print the search results"""
        print(f"\n{'='*80}")
        print(f"Query: '{query}'")
        print(f"{'='*80}")
        print(f"\nTop {len(results)} most relevant sentences:\n")
        for i, (sentence, score) in enumerate(results, 1):
            print(f"{i}. [Similarity: {score:.4f}]")
            print(f"   {sentence}\n")


def main():
    """Main function to run the similarity search"""
   
    searcher = EmbeddingSimilaritySearch("intfloat/e5-small-v2")
    
   
    pdf_path = "sample.pdf"
    sentences = searcher.extract_text_from_pdf(pdf_path)
    
   
    sentences = sentences[:5]
    print(f"\nUsing {len(sentences)} sentences for embedding:")
    for i, sent in enumerate(sentences, 1):
        print(f"{i}. {sent}")
    
   
    searcher.embed_sentences(sentences)
    
    
    test_queries = [
        "What is machine learning?",
        "How do computers understand language?",
        "What are vector embeddings?",
        "artificial intelligence"
    ]
    
    print("\n" + "="*80)
    print("PERFORMING SIMILARITY SEARCHES")
    print("="*80)
    
    for query in test_queries:
        results = searcher.similarity_search(query, top_k=2)
        searcher.print_results(query, results)


if __name__ == "__main__":
    main()


"""
Tool implementations for ReAct agent
"""

import re
from typing import List, Optional
import wikipediaapi
import json
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

class WikipediaSearchTool:
    """
    Simulated Wikipedia search tool for ReAct agent.
    In production, integrate with actual Wikipedia API.
    """
    
    def search(self, query: str) -> str:
        """
        Search for a Wikipedia article.
        
        Args:
            query: Search query
            
        Returns:
            Article snippet or "Article not found" message
        """
        # Clean the query
        query = query.strip()
        
        # Check mock database
        for title, content in self.mock_db.items():
            if query.lower() in title.lower():
                return content
        
        # If not found in mock, return message
        return f"Could not find ['{query}']. Try a different search term."
    
    def lookup(self, query: str) -> str:
        """
        Lookup specific information in the current article.
        This is useful for extracting specific facts.
        
        Args:
            query: What to look up
            
        Returns:
            Relevant sentence(s) or "Not found" message
        """
        # In real implementation, this would search within the current article
        # For now, simplified version
        return f"Lookup functionality would search for: {query}"


class WikipediaAPITool:
    """
    Real Wikipedia API integration using the wikipedia-api package.
    Install with: pip install wikipedia-api
    """
    
    def search(self, query: str, sentences: int = 3) -> str:
        wiki_wiki = wikipediaapi.Wikipedia(
            user_agent="MyProjectName (merlin@example.com)", language="en"
        )
        page = wiki_wiki.page(query)
        return page.summary
    
class wikisearch:
    def __init__(
        self,
        corpus_path="/home/wanghy/code/ReARTeR-main/Dataset/MMQA/corpus/wiki18_100w.jsonl",
        index_path="/home/wanghy/code/ReARTeR-main/Dataset/MMQA/indexs/wiki18_100w_e5.index",
        embed_model="/home/LLM/e5-base-v2",
        device="cuda"
    ):
        self.model = SentenceTransformer(embed_model, device=device)

        print("loading index.....")
        self.index = faiss.read_index(index_path)

        if hasattr(self.index, "nprobe"):
            self.index.nprobe = 64

        self.docs = []
        with open(corpus_path, "r", encoding="utf-8") as f:
            for line in f:
                self.docs.append(json.loads(line))

        assert len(self.docs) == self.index.ntotal

    def _clean_contents(self, s: str, max_chars: int = 1000):
        s = s.replace("\\n", "\n")
        s = re.sub(r"\s+", " ", s).strip()
        return s[:max_chars]

    def search(self, query: str, top: int = 3) -> str:
        query = f"query: {query}"

        q_emb = self.model.encode(
            query,
            normalize_embeddings=True,
            convert_to_numpy=True
        ).astype("float32")

        scores, indices = self.index.search(
            np.expand_dims(q_emb, axis=0),
            top
        )

        results = []
        for idx in indices[0]:
            if idx < 0:
                continue
            doc = self.docs[idx]
            contents = self._clean_contents(doc.get("contents", ""))
            results.append(contents)
        # print("++++++++results=", "\n\n".join(results))
        return "\n\n".join(results) if results else "No relevant Wikipedia passages found."

class CalculatorTool:
    """Simple calculator for numerical reasoning tasks"""
    
    def calculate(self, expression: str) -> str:
        """
        Evaluate a mathematical expression.
        
        Args:
            expression: Math expression (e.g., "2 + 2", "10 * 5")
            
        Returns:
            Result or error message
        """
        try:
            # Clean the expression
            expression = expression.strip()
            
            # Only allow safe operations
            allowed_chars = set('0123456789+-*/().() ')
            if not all(c in allowed_chars for c in expression):
                return "Error: Invalid characters in expression"
            
            # Evaluate
            result = eval(expression)
            return str(result)
            
        except Exception as e:
            return f"Error calculating '{expression}': {str(e)}"


def create_tools(use_real_wikipedia: bool = False):
    """
    Create tools dictionary for ReAct agent.
    
    Args:
        use_real_wikipedia: Whether to use real Wikipedia API
        
    Returns:
        Dictionary mapping tool names to functions
    """
    if use_real_wikipedia:
        # wiki = WikipediaAPITool()
        # search_func = wiki.search
        wiki = wikisearch()
        search_func = wiki.search
    else:
        wiki = WikipediaSearchTool()
        search_func = wiki.search
    
    calc = CalculatorTool()
    
    tools = {
        "Search": search_func,
        "Lookup": wiki.lookup if hasattr(wiki, 'lookup') else lambda x: "Lookup not available",
        "Calculate": calc.calculate,
        "Finish": lambda x: x,  # Finish returns the answer as-is
    }
    
    return tools


# Example usage and testing
if __name__ == "__main__":
    # Test mock Wikipedia
    print("Testing Mock Wikipedia Tool:")
    wiki = wikisearch()
    print(wiki.search("Colorado orogeny"))
    print("\n" + "="*50 + "\n")
    print(wiki.search("High Plains"))
    print("\n" + "="*50 + "\n")
    
    # Test calculator
    print("Testing Calculator Tool:")
    calc = CalculatorTool()
    print(f"2 + 2 = {calc.calculate('2 + 2')}")
    print(f"10 * 5 + 3 = {calc.calculate('10 * 5 + 3')}")
    print("\n" + "="*50 + "\n")
    
    # Create tools dictionary
    print("Available tools:")
    tools = create_tools(use_real_wikipedia=False)
    for tool_name in tools.keys():
        print(f"  - {tool_name}")

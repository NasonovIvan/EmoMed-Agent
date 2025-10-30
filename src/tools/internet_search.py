import os

from dotenv import load_dotenv
from tavily import TavilyClient

load_dotenv()

TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
if not TAVILY_API_KEY:
    raise ValueError("TAVILY_API_KEY not found in environment variables.")

tavily_client = TavilyClient(TAVILY_API_KEY)

def search_internet(query: str):
    """Function to search the internet via Tavily."""
    try:
        response = tavily_client.search(query=query, max_results=3)
        results = [f"Title: {item['title']}\nURL: {item['url']}\nContent: {item['content']}" for item in response.get('results', [])]
        return "\n\n".join(results)
    except Exception as e:
        return f"Error during internet search: {str(e)}"

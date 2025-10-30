import os
import uuid

from dotenv import load_dotenv
from medisearch_client import Filters, MediSearchClient, Settings

load_dotenv()

MEDISEARCH_API_KEY = os.getenv("MEDISEARCH_API_KEY")
if not MEDISEARCH_API_KEY:
    raise ValueError("MEDISEARCH_API_KEY not found in environment variables.")

medisearch_client = MediSearchClient(api_key=MEDISEARCH_API_KEY)

def search_medical(query: str):
    """
    Function to search medical information via Medisearch.
    """
    try:
        filters = Filters(
            sources=[
                "scientificArticles",
                "internationalHealthGuidelines"
            ],
            year_start=2020,
            article_types=[
                "metaAnalysis",
                "clinicalTrials",
                "observationalStudies"
            ]
        )

        settings = Settings(
            language="English",
            model_type="standard"
        )

        responses = medisearch_client.send_message(
            conversation=[query],
            conversation_id=str(uuid.uuid4()),
            settings=settings
        )

        if isinstance(responses, list) and len(responses) > 0:
            med_response_text = str(responses[0]['data'])
        else:
            med_response_text = "No response received from Medisearch or response is empty."

        return med_response_text

    except Exception as e:
        print(f"Error calling Medisearch: {e}")
        return f"Error during medical search: {str(e)}"

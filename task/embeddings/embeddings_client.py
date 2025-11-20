import json
import requests

DIAL_EMBEDDINGS = 'https://ai-proxy.lab.epam.com/openai/deployments/{model}/embeddings'


class DialEmbeddingsClient:
    """Client for interacting with DIAL Embeddings API"""

    def __init__(self, deployment_name: str, api_key: str):
        """
        Initialize embeddings client
        :param deployment_name: Model deployment name (e.g., 'text-embedding-3-small-1')
        :param api_key: DIAL API key for authentication
        """
        self.deployment_name = deployment_name
        self.api_key = api_key

    def get_embeddings(self, texts: list[str], dimensions: int) -> dict[int, list[float]]:
        """
        Get embeddings for a list of text inputs
        :param texts: List of text strings to embed
        :param dimensions: Number of dimensions for the embedding vectors
        :return: Dictionary mapping original text index to embedding vector
        """
        headers = {
            "api-key": self.api_key,
            "Content-Type": "application/json"
        }

        # Prepare request payload according to DIAL API specs
        payload = {
            "input": texts,
            "dimensions": dimensions
        }

        # Format endpoint URL with deployment name
        endpoint = DIAL_EMBEDDINGS.format(model=self.deployment_name)

        # Send request to DIAL API
        response = requests.post(
            url=endpoint,
            headers=headers,
            json=payload,
            timeout=30
        )
        response.raise_for_status()

        # Parse response and extract embeddings
        embeddings_data = response.json()['data']

        # Map embeddings to their original text indexes
        return {
            item['index']: item['embedding']
            for item in embeddings_data
        }
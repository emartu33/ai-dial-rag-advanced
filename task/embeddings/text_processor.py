from enum import StrEnum
import psycopg2
from psycopg2.extras import RealDictCursor
from task.embeddings.embeddings_client import DialEmbeddingsClient
from task.utils.text import chunk_text


class SearchMode(StrEnum):
    EUCLIDIAN_DISTANCE = "euclidean"
    COSINE_DISTANCE = "cosine"


class TextProcessor:
    """Handles text processing, embedding storage, and vector search operations"""

    def __init__(self, embeddings_client: DialEmbeddingsClient, db_config: dict):
        self.embeddings_client = embeddings_client
        self.db_config = db_config

    def _get_connection(self):
        """Create a new database connection"""
        return psycopg2.connect(
            host=self.db_config['host'],
            port=self.db_config['port'],
            database=self.db_config['database'],
            user=self.db_config['user'],
            password=self.db_config['password']
        )

    def process_text_file(self, file_path: str, chunk_size: int, overlap: int,
                          dimensions: int, truncate: bool = True):
        """
        Process and store document embeddings
        :param file_path: Path to text file to process
        :param chunk_size: Number of characters per text chunk
        :param overlap: Character overlap between chunks
        :param dimensions: Embedding dimensions size
        :param truncate: Whether to clear existing vectors
        """
        # Clear existing data if needed
        if truncate:
            self._truncate_table()

        # Read and chunk the document
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()
        chunks = chunk_text(text, chunk_size, overlap)

        # Generate embeddings for all chunks
        embeddings = self.embeddings_client.get_embeddings(chunks, dimensions)

        # Store chunks with embeddings
        for idx, chunk in enumerate(chunks):
            self._save_chunk(
                document_name=file_path,
                text=chunk,
                embedding=embeddings[idx]
            )

    def _truncate_table(self):
        """Clear all records from vectors table"""
        with self._get_connection() as conn:
            with conn.cursor() as cursor:
                cursor.execute("TRUNCATE TABLE vectors")
            conn.commit()

    def _save_chunk(self, document_name: str, text: str, embedding: list[float]):
        """Store a single text chunk with its embedding"""
        with self._get_connection() as conn:
            with conn.cursor() as cursor:
                cursor.execute(
                    "INSERT INTO vectors (document_name, text, embedding) "
                    "VALUES (%s, %s, %s::vector)",
                    (document_name, text, embedding)
                )
            conn.commit()

    def search(self, mode: SearchMode, query: str,
               top_k: int = 5, min_score: float = 0.5, dimensions: int = 1536):
        """
        Perform semantic search on stored vectors
        :param mode: Distance metric to use
        :param query: User's search query
        :param top_k: Number of results to return
        :param min_score: Minimum similarity score threshold
        :param dimensions: Embedding dimensions size
        :return: List of relevant text chunks
        """
        # Generate query embedding
        query_embedding = self.embeddings_client.get_embeddings([query], dimensions)[0]

        # Choose distance operator based on search mode
        operator = "<=>" if mode == SearchMode.COSINE_DISTANCE else "<->"

        query_sql = f"""
            SELECT text, 
                   embedding {operator} %s::vector AS score
            FROM vectors
            WHERE embedding {operator} %s::vector < %s
            ORDER BY score
            LIMIT %s
        """

        with self._get_connection() as conn:
            with conn.cursor(cursor_factory=RealDictCursor) as cursor:
                cursor.execute(query_sql, (
                    query_embedding,
                    query_embedding,
                    min_score,
                    top_k
                ))
                results = cursor.fetchall()

        return [result['text'] for result in results]
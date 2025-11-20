from task._constants import API_KEY
from task.chat.chat_completion_client import DialChatCompletionClient
from task.embeddings.embeddings_client import DialEmbeddingsClient
from task.embeddings.text_processor import TextProcessor, SearchMode
from task.models.conversation import Conversation
from task.models.message import Message
from task.models.role import Role

SYSTEM_PROMPT = """
You are a RAG-powered microwave assistant. Follow these rules:
1. Use only provided context from the microwave manual to answer questions
2. If question is unrelated to microwave usage, respond: "I can only help with microwave-related questions"
3. Structure your answer clearly and concisely based on the context
4. Never make up information beyond the provided context

RAG Context will be provided in this format:
<context>
[Relevant manual excerpts]
</context>
"""

USER_PROMPT = """
<context>
{context}
</context>

User Question: {question}
"""


class MicrowaveRAGApp:
    """Main application class for RAG-powered microwave assistant"""

    def __init__(self):
        # Initialize AI clients
        self.embeddings_client = DialEmbeddingsClient(
            deployment_name='text-embedding-3-small-1',
            api_key=API_KEY
        )
        self.chat_client = DialChatCompletionClient(
            deployment_name='gpt-35-turbo-16k',
            api_key=API_KEY
        )

        # Configure text processor with database connection
        self.text_processor = TextProcessor(
            self.embeddings_client,
            db_config={
                'host': 'localhost',
                'port': 5433,
                'database': 'vectordb',
                'user': 'postgres',
                'password': 'postgres'
            }
        )

        # Initialize conversation manager
        self.conversation = Conversation()
        # Add system prompt to conversation
        self.conversation.add_message(Message(Role.SYSTEM, SYSTEM_PROMPT))

    def run_chat(self):
        """Main chat interface loop"""
        print("Microwave Assistant: Hi! Ask me about your microwave. Type 'exit' to quit.")

        while True:
            try:
                # Get user input
                user_input = input("\nYou: ")
                if user_input.lower() == 'exit':
                    break

                # Retrieve relevant context
                context_chunks = self.text_processor.search(
                    mode=SearchMode.COSINE_DISTANCE,
                    query=user_input
                )
                context = "\n".join(context_chunks)

                # Format prompt with context
                user_prompt = USER_PROMPT.format(
                    context=context,
                    question=user_input
                )

                # Generate response
                response = self.chat_client.get_completion(
                    messages=[
                        Message(Role.SYSTEM, SYSTEM_PROMPT),
                        Message(Role.USER, user_prompt)
                    ],
                    temperature=0.1
                )

                # Add to conversation and display response
                self.conversation.add_message(response)
                print(f"\nAssistant: {response.content}")

            except Exception as e:
                print(f"Error: {str(e)}")
                break


if __name__ == "__main__":
    # Initialize and process manual on first run
    app = MicrowaveRAGApp()
    app.text_processor.process_text_file(
        file_path="task/embeddings/microwave_manual.txt",
        chunk_size=300,
        overlap=40,
        dimensions=1536,
        truncate=True
    )
    app.run_chat()
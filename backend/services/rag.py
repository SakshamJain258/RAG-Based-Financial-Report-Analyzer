from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
from config import Settings
from services.vectorstore import VectorStoreService


class RAGService:
    def __init__(self, settings: Settings, vector_service: VectorStoreService):
        self.settings = settings
        self.vector_service = vector_service

        self.llm = ChatOllama(
            base_url=settings.ollama_base_url,
            model=settings.ollama_model,
            temperature=0.7,
        )

        self.prompt_template = PromptTemplate(
            template="""You are a helpful assistant that answers questions based on the provided context.
Use the following pieces of context to answer the question. If you don't know the answer based on the context, say so.

Context:
{context}

Question: {question}

Answer:""",
            input_variables=["context", "question"],
        )

    def query(self, question: str, chat_history: list[dict] = None) -> dict:
        """Query the RAG system with a question."""
        chat_history = chat_history or []

        # Get retriever
        retriever = self.vector_service.get_retriever(k=self.settings.top_k)

        # Retrieve relevant documents
        docs = retriever.invoke(question)

        if not docs:
            return {
                "answer": "I don't have any documents to answer your question. Please upload some documents first.",
                "sources": [],
            }

        # Build context from retrieved documents
        context = "\n\n".join([doc.page_content for doc in docs])

        # Format chat history for context
        history_text = ""
        if chat_history:
            for msg in chat_history[-5:]:  # Last 5 messages for context
                role = msg.get("role", "user")
                content = msg.get("content", "")
                history_text += f"{role.capitalize()}: {content}\n"

        # Build prompt with history
        if history_text:
            full_question = f"Previous conversation:\n{history_text}\n\nCurrent question: {question}"
        else:
            full_question = question

        # Format prompt
        prompt = self.prompt_template.format(context=context, question=full_question)

        # Generate response
        response = self.llm.invoke(prompt)

        # Extract sources
        sources = []
        seen_sources = set()
        for doc in docs:
            source = doc.metadata.get("source", "Unknown")
            chunk_idx = doc.metadata.get("chunk_index", 0)
            source_key = f"{source}_{chunk_idx}"

            if source_key not in seen_sources:
                seen_sources.add(source_key)
                sources.append({
                    "filename": source,
                    "chunk_index": chunk_idx,
                    "snippet": doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content,
                })

        return {
            "answer": response.content,
            "sources": sources,
        }

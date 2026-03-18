import fitz  # PyMuPDF
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from config import Settings


class DocumentService:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def update_splitter(self, settings: Settings):
        """Update text splitter with new settings."""
        self.settings = settings
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def extract_text_from_pdf(self, pdf_path: str) -> str:
        """Extract text from PDF using PyMuPDF."""
        doc = fitz.open(pdf_path)
        text = ""

        for page_num in range(len(doc)):
            page = doc.load_page(page_num)
            text += page.get_text()

        doc.close()
        return text

    def process_pdf(self, pdf_path: str, filename: str) -> list[Document]:
        """Process PDF and return chunked documents."""
        # Extract text
        text = self.extract_text_from_pdf(pdf_path)

        if not text.strip():
            raise ValueError(f"No text could be extracted from {filename}")

        # Create document with metadata
        doc = Document(
            page_content=text,
            metadata={"source": filename},
        )

        # Split into chunks
        chunks = self.text_splitter.split_documents([doc])

        # Add chunk index to metadata
        for i, chunk in enumerate(chunks):
            chunk.metadata["chunk_index"] = i

        return chunks

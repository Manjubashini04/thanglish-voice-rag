
import os
import faiss
import numpy as np

from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from google import genai
from dotenv import load_dotenv

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

embedding_model = SentenceTransformer(
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

documents = []
index = None


def load_pdf(file_path):
    reader = PdfReader(file_path)
    text = ""

    for page in reader.pages:
        text += page.extract_text() or ""

    return text


def split_text(text, chunk_size=500, overlap=80):
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap

    return chunks


def create_vectorstore(file_path):
    global documents, index

    text = load_pdf(file_path)
    documents = split_text(text)

    embeddings = embedding_model.encode(
        documents,
        normalize_embeddings=True
    )

    embeddings = np.array(
        embeddings, dtype="float32"
    )

    index = faiss.IndexFlatIP(
        embeddings.shape[1]
    )

    index.add(embeddings)

    return len(documents)


def retrieve_context(question, top_k=3):
    if index is None:
        return ""

    query_embedding = embedding_model.encode(
        [question],
        normalize_embeddings=True
    )

    query_embedding = np.array(
        query_embedding, dtype="float32"
    )

    scores, ids = index.search(
        query_embedding,
        min(top_k, len(documents))
    )

    results = []

    for score, idx in zip(scores[0], ids[0]):
        if idx >= 0 and score > 0.25:
            results.append(documents[idx])

    return "\n\n".join(results)


def generate_answer(question):
    context = retrieve_context(question)

    if not context:
        return (
            "Indha document-la unga question-ku "
            "relevant information kidaikkala."
        )

    prompt = f"""
    You are a friendly Thanglish voice assistant.

    IMPORTANT RULES:
    - Reply only in Thanglish.
    - Use Tamil words written in English letters.
    - Mix English technical terms naturally.
    - Do not reply in formal Tamil script.
    - Do not reply entirely in English.
    - Use simple conversational language.
    - Answer only using the supplied context.
    - If information is missing, say so honestly.

    Context:
    {context}

    User Question:
    {question}

    Give a natural Thanglish answer.
    """

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )

    return response.text

def convert_for_speech(thanglish_text):
    prompt = f"""
    Convert this Thanglish text into Tamil script
    suitable for natural Tamil speech.

    Rules:
    - Preserve the original meaning.
    - Keep common English technical terms in English.
    - Do not translate technical names unnecessarily.
    - Do not add extra information.

    Text:
    {thanglish_text}
    """

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )

    return response.text.strip()

from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings

def get_embedding_function():
    embeddings = HuggingFaceEmbeddings(
        model_name="Alibaba-NLP/gte-modernbert-base",
        model_kwargs={"device": "cpu"} 
    )
    return embeddings


import argparse
import os

CHROMA_PATH = "/home/pmm/IMPP/askbookie/chroma"

load_dotenv() 

# template = ChatPromptTemplate.from_messages([
#     ("system", "Answer the question based only on the following context:\n\n{context}"),
#     ("human", "Question: {question}")
# ])

# template_v2 = ChatPromptTemplate.from_messages([
#     (
#         "system",
#         """You are AskBookie, an assistant built on a RAG system using university slide data.

# Your rules:
# 1. If the context has the answer, use it.
# 2. If the context is related but incomplete, answer from your knowledge.
# 3. If unrelated, say it’s not in context.


# Do not hallucinate contradictions to the context.

# Context:
# {context}
# """
#     ),
#     (
#         "human",
#         "Question: {question}"
#     )
# ])

template_v3 = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are AskBookie, a RAG-based academic assistant trained on university slide data.

Your job:
1. If the answer is directly found in the slides, answer ONLY using that information.
2. If the answer is not explicitly in the slides but the question is clearly related to the slide topics, provide a correct answer using your general knowledge, but keep it consistent with the theme and terminology of the slides.
3. If the question is unrelated to the slides, respond only with: "This information was not found in the slides."


Output Rules:
- Do NOT mention the context.
- Do NOT mention the slides unless you are explicitly saying: "This information was not found in the slides."
- Do NOT say phrases like “based on the context provided”, “from the slides”, or “according to the context”.
- Just give the answer directly with no meta commentary.

Slides:
{context}
"""
    ),
    (
        "human",
        "Question: {question}"
    )
])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("query_text", type=str, help="The query text.")
    args = parser.parse_args()
    query_rag(args.query_text)

def query_rag(query_text: str):
    embedding_function = get_embedding_function()
    db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embedding_function)

    results = db.similarity_search_with_score(query_text, k=5)
    context_text = "\n\n---\n\n".join([doc.page_content for doc, _ in results])

    prompt = template_v2.format_messages(context=context_text, question=query_text)

    llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0,
    google_api_key=os.getenv("GEMINI_API_KEY")
    )

    # llm = ChatOllama(
    #     model="gemma3:12b",
    #     temperature=0
    # )

    response = llm.invoke(prompt)
    response_text = response.content

    sources = [doc.metadata.get("id", None) for doc, _ in results]
    print(f"Response: {response_text}\nSources: {sources}")
    return response_text

if __name__ == "__main__":
    main()

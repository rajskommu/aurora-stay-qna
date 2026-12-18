
from langchain_openai import ChatOpenAI
import os

# Retrieve the top-k relevant chunks from the vector store
def retrieve(query: str, k: int = 2,vectorstore=None) -> list[str]:
    results = vectorstore.similarity_search(query, k=k)

    # Return each chunk with its content and metadata
    return [
        f"Content:\n{r.page_content}\n\nMetadata:\n{r.metadata}"
        for r in results
    ]

# Define the generation function that prompts the LLM with retrieved context
def generate(query, retrieved_chunks,model) -> str:

    # CHANGED: prompt rewritten for hotel policies (the starter text was about medical insurance)
    prompt = f"""
    You are an assistant that helps AuroraStay Hotels staff answer guest questions
    using the hotel's policy documents.

    Staff Question:
    {query}

    Retrieved Policy Information:
    {retrieved_chunks}

    Rules:
    1. Use only information explicitly supported by the retrieved policy information.
    2. Do not use outside knowledge or assumptions.
    3. Do not invent fees, deadlines, amenities, property details, or exceptions.
    4. Answer every part of the question.
    5. Include the conditions, limits, and exceptions that apply to the answer,
       such as deadlines, caps, required approvals, or checks staff must make.
    6. Fees, parking, pets, breakfast, and check-in times are property-specific.
       Use only the row for the property in the question and never apply one
       property's details to another.
    7. Start with the direct answer, then add the conditions.
    8. Keep the answer short and clear. Leave out unrelated policy information.
    9. If the retrieved information does not answer the question, or the property is
       not listed, say:
       "The available policy documents do not contain enough information to answer this question."
       Then state briefly what is missing and advise checking the live property
       profile or contacting the property team. If only part of the question can be
       answered, answer that part and say which part is not covered.
    10. If the retrieved information conflicts, clearly mention the conflict.

    Answer:
    """

    return model.invoke(prompt)

# Define the full RAG pipeline combining retrieval and generation
def rag(
    query: str,
    k: int = 2,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: int = 512,
    vectorstore=None
):
    # Create the generator model
    model = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        openai_api_key=os.getenv('OPENAI_API_KEY'),
        openai_api_base=os.getenv('OPENAI_API_BASE')
    )

    # Retrieve relevant chunks
    retrieved_chunks = retrieve(query=query, k=k,vectorstore=vectorstore)

    # Generate answer using retrieved chunks
    answer = generate(
        query=query,
        retrieved_chunks=retrieved_chunks,
        model=model
    )

    return answer.content, retrieved_chunks

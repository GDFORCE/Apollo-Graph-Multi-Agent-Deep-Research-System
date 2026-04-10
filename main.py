from langchain.chat_models import init_chat_model
from langchain_core.tools import tool
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_exa import ExaSearchRetriever
from langchain_postgres import PGVector
from langchain_google_genai import GoogleGenerativeAIEmbeddings 
import os 
from typing import TypedDict, Annotated
from pydantic import BaseModel, Field
import operator

llm = init_chat_model(
    model="gemini-2.5-flash",
    model_provider="google_genai",
    temperature = 0
)

Exa = ExaSearchRetriever(k=5, use_autoprompt=True)

embeddings_model = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")

CONNECTION_STRING = os.environ.get("DATABASE_URL")

vector_store = PGVector(
    embeddings=embeddings_model,
    connection=CONNECTION_STRING,
    use_jsonb=True
)


# tools

@tool
def search_tool(query):
    """Searches the web for a given research query, extracts the full text, 
    and saves it to the vector database. 
    Use this tool whenever you need to gather new information from the internet."""

    docs = Exa.invoke(query)

    if not docs:
        return "No results found on this topic"
    
    text_spliters = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = text_spliters.split_documents(docs)

    for chunk in chunks:
        chunk.metadata['research_query'] = query

    vector_store.add_documents(chunks)

    return f'SuccessFully Stored the doc in the database'

tools = [search_tool]

llm_with_tools = llm.bind_tools(tools)


# defing GraphState

class State(TypedDict):
    query: str
    Reasearch_questions: Annotated[list[str], operator.add]
    processed_questions: Annotated[list[str], operator.add]

    topic_summaries: Annotated[list[str], operator.add]

    knowledge_gaps: list[str]
    final_report: str


class Reaserchplan(BaseModel):
    questions: list[str] = Field(description="A list of highly targeted search queries. Generate exactly as many as needed to comprehensively cover the core topics of the user's request.")


# agents

def planner_agent(State):
    """Takes the main query and dynamically breaks it into the required number of search questions."""

    main_query = State['query']

    prompt = f"""You are a master research planner. 
    Look at the user's query and break it down into distinct, highly targeted web search queries.
    
    INSTRUCTIONS:
    - Do not artificially inflate the number of questions.
    - If the query is simple, 1-2 questions is fine.
    - If the query is highly complex, generate 4-6 questions to cover all necessary angles.
    - Focus on finding factual, foundational data.
    
    User Query: {main_query}"""

    structed_output = llm.with_structured_output(Reaserchplan)

    result = structed_output.invoke(prompt)

    print(f"[Planner] Generated {len(result.questions)} questions: {result.questions}")

    return {'Reasearch_questions': result.questions}



def search_agent(State):
    """Executes the search, saves to DB, and generates a summary for the running index."""
    
    all_questions = State.get("Reasearch_questions", [])
    processed = State.get("processed_questions", [])

    new_questions = [q for q in all_questions if q not in processed]

    if not new_questions:
        print("[search_agent] No new Question to process")
        return {"processed_questions": []}
    
    new_summaries = []
    
    for q in new_questions:
        print(f"[search_agent] 🔍 Running web search for: '{q}'")
        
        docs = Exa.invoke(q)
        
        if docs:
            text_spliters = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
            chunks = text_spliters.split_documents(docs)
            for chunk in chunks:
                chunk.metadata['research_query'] = q
            vector_store.add_documents(chunks)
            
            sample_text = "\n".join([doc.page_content for doc in chunks[:4]])
            summary_prompt = f"Extract the 3 most important factual bullet points from this text regarding '{q}':\n\n{sample_text}"
            
            summary_response = llm.invoke(summary_prompt) 
            
            formatted_summary = f"Topic: {q}\nFindings:\n{summary_response.content}\n"
            new_summaries.append(formatted_summary)

    return {
        'processed_questions': new_questions,
        'topic_summaries': new_summaries
    }



class CriticStructure(BaseModel):
    has_gaps: bool = Field(description="True if critical information is missing to fully answer the original query or if u think any more information should be added, False if we have enough context.")
    knowledge_gaps: list[str] = Field(description="List of specific missing details. Empty if has_gaps is False.")
    new_search_questions: list[str] = Field(description="1-3 new, highly specific search queries to find the missing info. Empty if has_gaps is False.")


def critic_agent(State):
    """Evaluates the running index to check for gaps."""

    query = State["query"]
    summaries = State.get("topic_summaries", [])
    processed = State.get("processed_questions", [])

    index_text = "\n".join(summaries)

    prompt = f"""You are Hermes, a rigorous research critic.
    The user wants a comprehensive answer to: "{query}"
    
    Here is the running index of what we have successfully researched so far:
    <index>
    {index_text}
    </index>
    
    INSTRUCTIONS:
    1. Analyze our running index against the user's query. 
    2. Is there any critical information missing that prevents us from writing a complete, expert-level report?
    3. If yes, identify the gaps and generate up to 3 new specific search queries to fill them.
    4. If no, and the index shows a solid foundation, set has_gaps to False.
    """

    structured_llm = llm.with_structured_output(CriticStructure)
    result = structured_llm.invoke(prompt)

    if result.has_gaps and len(result.new_search_questions) > 0:
        if len(processed) >= 8: 
            return {"knowledge_gaps": []}
            
        return {
            "knowledge_gaps": result.knowledge_gaps,
            "Reasearch_questions": result.new_search_questions
        }
    
    else:
        return {
            "knowledge_gaps": []
        }
    
    
def writer_agent(State):

    """Drafts the final comprehensive research report based on gathered summaries."""

    query = State['query']

    summaries =State.get("topic_summaries",[])

    index_text = '\n'.join(summaries)

    prompt = f"""You are Lead Synthesizer.
    The user asked: "{query}"
    
    Here is the complete research index we gathered:
    <index>
    {index_text}
    </index>
    
    Write a highly professional, comprehensive, and well-structured final report answering the user's query.
    Use Markdown formatting (headers, bullet points).
    Only use the facts provided in the index.
    """

    response = llm.invoke(prompt)

    return {'final_report':response.content}



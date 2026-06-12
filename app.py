from dotenv import load_dotenv
load_dotenv()


from langchain_community.document_loaders import PyPDFLoader, PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_groq import ChatGroq
from langchain_community.vectorstores import InMemoryVectorStore
from langchain.agents import create_agent
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
import streamlit as st


# data in st session

if "document_uploaded" not in st.session_state:
    st.session_state.document_uploaded = False
    
if "agent" not in st.session_state:
    st.session_state.agent = None
    
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
    
if "messages" not in st.session_state:
    st.session_state.messages = []
    

def process_document(path):
    
    #load the documents
    loader = PyPDFDirectoryLoader(path)
    docs = loader.load()

    # print(docs[0].page_content[:2000])

    #split into chunks
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splitted_docs = splitter.split_documents(documents=docs)

    #embedding and vector DB
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    vector_db = InMemoryVectorStore.from_documents(
        documents=splitted_docs,
        embedding=embeddings
    )

    #create a agent - llm, tool, system prompt
    llm = ChatOllama(model="qwen3:4b")
    groq_llm = ChatGroq(model="openai/gpt-oss-120b")

    @tool
    def retrieve_context(query:str):
        """ Retrieve Documents relevant to a query from the knowledge base. """
        
        docs= vector_db.similarity_search(query=query, k=5)
        
        results = []

        for doc in docs:
            results.append(
                f"Source: {doc.metadata.get('source')}\n{doc.page_content}"
            )

        return "\n\n".join(results)


    system_prompt = """
    You are a document assistant.

    Always use retrieve_context before answering.

    Answer only from the retrieved context.

    If information is unavailable in the context,
    say so clearly.

    Do not make up information.
    """


    memory = InMemorySaver()

    #agent creation
    agent = create_agent(
        model= groq_llm,
        tools=[retrieve_context],
        system_prompt=system_prompt,
        checkpointer= memory
    )

    st.session_state.agent = agent
    st.session_state.document_uploaded = True

#upload UI
if not st.session_state.document_uploaded:
    uploaded = st.file_uploader(label="Select PDF file", type=["pdf"], accept_multiple_files=True)
    if uploaded:
        with st.spinner("Processing..."):
            path = "./docs_files/"
            for file in uploaded:
                with open(path + file.name, 'wb') as f:
                    f.write(file.getvalue())
                    
            process_document(path)
            st.rerun()
            
#chat UI
if st.session_state.document_uploaded and st.session_state.agent:
    
    for message in st.session_state.messages:
        role = message.get("role")
        content = message.get("content")
        st.chat_message(role).markdown(content)
    
    query = st.chat_input("Ask anything related to uploaded documents")
    if query:
        st.session_state.messages.append({"role":"user", "content":query})
        
        st.chat_message("user").markdown(query)
        response = st.session_state.agent.invoke(
            {"messages":[{"role":"user", "content":query}]},
            {"configurable":{"thread_id":1}}
        )
        
        answer = response["messages"][-1].content
        st.chat_message("ai").markdown(answer)
        st.session_state.messages.append({"role":"ai", "content":answer})
        
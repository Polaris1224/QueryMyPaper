import streamlit as st
import os
from langchain_groq import ChatGroq
from langchain_community.utilities import ArxivAPIWrapper, WikipediaAPIWrapper
from langchain_community.tools import ArxivQueryRun, WikipediaQueryRun, DuckDuckGoSearchRun
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from langchain_core.tools import tool
from dotenv import load_dotenv
import uuid

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="Research Agent - Groq Powered",
    page_icon="🔬",
    layout="wide"
)

st.title("🔬 Research Agent with AI & RAG")
st.markdown("**Powered by Groq Qwen3-32B | AI Agents + Qdrant Vector Database**")

# Sidebar Configuration
st.sidebar.header("⚙️ Settings")
groq_key = st.sidebar.text_input("Groq API Key", type="password", value=os.getenv("GROQ_API_KEY", ""))

st.sidebar.subheader("🤖 Model Configuration")
model_name = st.sidebar.selectbox(
    "Select Model",
    [
        "llama-3.3-70b-versatile",
        "llama-3.1-70b-versatile",
        "llama-3.1-8b-instant",
        "mixtral-8x7b-32768",
    ],
    index=0
)

temperature = st.sidebar.slider("Temperature", 0.0, 1.0, 0.3, 0.05)
max_tokens = st.sidebar.slider("Max Tokens", 512, 8192, 4096, 256)

st.sidebar.subheader("🛠️ AI Agent Tools")
enable_search = st.sidebar.toggle("🌐 DuckDuckGo Search", True)
enable_wiki = st.sidebar.toggle("📚 Wikipedia", True)
enable_arxiv = st.sidebar.toggle("📄 arXiv Papers", True)

st.sidebar.subheader("📊 Qdrant Configuration")
use_local_qdrant = st.sidebar.toggle("Use Local Qdrant", True, help="Toggle to use local in-memory Qdrant or remote server")

if not use_local_qdrant:
    qdrant_url = st.sidebar.text_input("Qdrant URL", value=os.getenv("QDRANT_URL", "http://localhost:6333"))
    qdrant_api_key = st.sidebar.text_input("Qdrant API Key (optional)", type="password", value=os.getenv("QDRANT_API_KEY", ""))
else:
    qdrant_url = None
    qdrant_api_key = None

st.sidebar.subheader("📑 Research Papers (Optional)")
uploaded_files = st.sidebar.file_uploader(
    "Upload PDF Research Papers",
    type="pdf",
    accept_multiple_files=True,
    help="Upload research papers to create a vector database for querying"
)

# Initialize embeddings
@st.cache_resource
def get_embeddings():
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

embeddings = get_embeddings()

# Initialize Qdrant client
@st.cache_resource
def get_qdrant_client(_use_local, _url, _api_key):
    """Initialize Qdrant client based on configuration"""
    if _use_local:
        return QdrantClient(location=":memory:")
    else:
        if _api_key:
            return QdrantClient(url=_url, api_key=_api_key)
        else:
            return QdrantClient(url=_url)

qdrant_client = get_qdrant_client(use_local_qdrant, qdrant_url, qdrant_api_key)

# Session state for chat history
if "messages" not in st.session_state:
    st.session_state["messages"] = [
        {"role": "assistant", "content": "👋 Hello! I'm your Research Agent. I can search the web, query academic databases, and analyze uploaded PDFs. How can I help you today?"}
    ]

if "vectorstore" not in st.session_state:
    st.session_state["vectorstore"] = None

if "collection_name" not in st.session_state:
    st.session_state["collection_name"] = f"research_papers_{uuid.uuid4().hex[:8]}"

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# Process uploaded PDFs
if uploaded_files:
    with st.sidebar.status("📥 Processing PDFs...", expanded=True) as status:
        try:
            documents = []
            for uploaded_file in uploaded_files:
                st.write(f"Loading {uploaded_file.name}...")
                
                # Save temporarily
                temp_path = f"./temp_{uploaded_file.name}"
                with open(temp_path, "wb") as f:
                    f.write(uploaded_file.getvalue())
                
                # Load PDF
                loader = PyPDFLoader(temp_path)
                docs = loader.load()
                documents.extend(docs)
                
                # Clean up
                if os.path.exists(temp_path):
                    os.remove(temp_path)
            
            st.write(f"✅ Loaded {len(documents)} pages")
            
            # Split documents
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=500,
                chunk_overlap=100
            )
            splits = text_splitter.split_documents(documents)
            st.write(f"✅ Created {len(splits)} chunks")
            
            # Create Qdrant vector store
            collection_name = st.session_state["collection_name"]
            
            vectorstore = QdrantVectorStore.from_documents(
                documents=splits,
                embedding=embeddings,
                url=qdrant_url if not use_local_qdrant else None,
                api_key=qdrant_api_key if not use_local_qdrant and qdrant_api_key else None,
                collection_name=collection_name,
                force_recreate=True,
                client=qdrant_client if use_local_qdrant else None
            )
            
            st.session_state["vectorstore"] = vectorstore
            
            status.update(label=f"✅ Processed {len(uploaded_files)} PDFs successfully!", state="complete")
            
        except Exception as e:
            status.update(label="❌ Error processing PDFs", state="error")
            st.error(f"Error: {str(e)}")

# Build tools using @tool decorator
def build_tools():
    tools = []
    
    # Add external search tools
    if enable_search:
        @tool
        def web_search(query: str) -> str:
            """Search the web for current information. Use for recent events, news, or general web searches."""
            search_tool = DuckDuckGoSearchRun()
            return search_tool.run(query)
        tools.append(web_search)
    
    if enable_arxiv:
        @tool
        def arxiv_search(query: str) -> str:
            """Search academic papers on arXiv. Use for scientific research, ML papers, physics, mathematics."""
            arxiv_wrapper = ArxivAPIWrapper(top_k_results=2, doc_content_chars_max=1000)
            arxiv_tool = ArxivQueryRun(api_wrapper=arxiv_wrapper)
            return arxiv_tool.run(query)
        tools.append(arxiv_search)
    
    if enable_wiki:
        @tool
        def wikipedia_search(query: str) -> str:
            """Get encyclopedic information from Wikipedia about topics, people, places, concepts, and history."""
            wiki_wrapper = WikipediaAPIWrapper(top_k_results=2, doc_content_chars_max=1000)
            wiki_tool = WikipediaQueryRun(api_wrapper=wiki_wrapper)
            return wiki_tool.run(query)
        tools.append(wikipedia_search)
    
    # Add PDF retriever tool if PDFs are uploaded
    if st.session_state["vectorstore"] is not None:
        @tool
        def search_research_papers(query: str) -> str:
            """Search through uploaded research papers. Use for questions specific to the uploaded PDFs."""
            try:
                retriever = st.session_state["vectorstore"].as_retriever(
                    search_kwargs={"k": 4}
                )
                docs = retriever.invoke(query)
                
                if not docs:
                    return "No relevant information found in the uploaded papers."
                
                # Format results
                results = []
                for i, doc in enumerate(docs, 1):
                    content = doc.page_content[:300]
                    source = doc.metadata.get('source', 'Unknown')
                    page = doc.metadata.get('page', 'Unknown')
                    results.append(f"[Result {i}] (Source: {source}, Page: {page})\n{content}...")
                
                return "\n\n".join(results)
            except Exception as e:
                return f"Error searching PDFs: {str(e)}"
        tools.append(search_research_papers)
    
    return tools

# Main chat interface
prompt = st.chat_input("Ask me anything about research topics or your uploaded papers...")

if prompt:
    if not groq_key:
        st.error("⚠️ Please enter your Groq API key in the sidebar.")
        st.stop()
    
    # Add user message to chat
    st.session_state["messages"].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)
    
    # Build tools list
    tools = build_tools()
    
    # Check if at least one tool is enabled
    if not tools:
        st.warning("⚠️ Please enable at least one tool or upload a PDF to use the agent.")
        st.stop()
    
    # Initialize Groq LLM
    llm = ChatGroq(
        groq_api_key=groq_key,
        model_name=model_name,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    
    # Bind tools to LLM
    llm_with_tools = llm.bind_tools(tools)
    
    # Execute query with the LLM
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                # Create messages for the LLM
                messages = [
                    {"role": "system", "content": "You are a helpful research assistant. Use the available tools to answer questions accurately and comprehensively. When using tools, explain what you're doing and synthesize the results into a clear answer."},
                    {"role": "user", "content": prompt}
                ]
                
                # Simple agent loop
                max_iterations = 5
                for iteration in range(max_iterations):
                    # Get response from LLM
                    response = llm_with_tools.invoke(messages)
                    
                    # Check if there are tool calls
                    if hasattr(response, 'tool_calls') and response.tool_calls:
                        # Execute tools
                        for tool_call in response.tool_calls:
                            tool_name = tool_call['name']
                            tool_args = tool_call['args']
                            
                            # Find and execute the tool
                            for tool in tools:
                                if tool.name == tool_name:
                                    st.write(f"🔧 Using tool: **{tool_name}**")
                                    tool_result = tool.invoke(tool_args)
                                    st.write(f"📊 Result preview: {str(tool_result)[:200]}...")
                                    
                                    # Add tool result to messages
                                    messages.append({
                                        "role": "assistant",
                                        "content": f"Using {tool_name} with query: {tool_args}"
                                    })
                                    messages.append({
                                        "role": "user",
                                        "content": f"Tool result: {tool_result}"
                                    })
                                    break
                    else:
                        # No more tool calls, we have the final answer
                        final_response = response.content
                        st.session_state["messages"].append({"role": "assistant", "content": final_response})
                        st.write(final_response)
                        break
                else:
                    # Max iterations reached
                    final_response = "I've reached the maximum number of tool uses. Here's what I found so far: " + response.content
                    st.session_state["messages"].append({"role": "assistant", "content": final_response})
                    st.write(final_response)
                
            except Exception as e:
                error_msg = f"Sorry, I encountered an error: {str(e)}"
                st.error(error_msg)
                st.session_state["messages"].append({"role": "assistant", "content": error_msg})

# Sidebar info
st.sidebar.markdown("---")
st.sidebar.subheader("ℹ️ About")
st.sidebar.info(
    """
    **Research Agent Features:**
    
    🌐 **Web Search** - Live web results via DuckDuckGo
    
    📚 **Wikipedia** - Encyclopedic knowledge
    
    📄 **arXiv** - Academic paper search
    
    🔍 **PDF Analysis** - Query uploaded research papers with Qdrant
    
    The agent intelligently combines multiple sources to provide comprehensive research answers.
    """
)

# Display active tools
st.sidebar.markdown("---")
st.sidebar.subheader("🔧 Active Tools")
active_tools = build_tools()
if active_tools:
    for tool in active_tools:
        st.sidebar.markdown(f"✅ {tool.name}")
else:
    st.sidebar.markdown("⚠️ No tools enabled")

# Display Qdrant status
st.sidebar.markdown("---")
st.sidebar.subheader("📊 Qdrant Status")
if use_local_qdrant:
    st.sidebar.markdown("✅ Using Local In-Memory Qdrant")
else:
    st.sidebar.markdown(f"✅ Connected to: `{qdrant_url}`")
if st.session_state["vectorstore"] is not None:
    st.sidebar.markdown(f"📚 Collection: `{st.session_state['collection_name']}`")
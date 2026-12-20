import os
import time
import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

st.set_page_config(page_title="RAG Study Assistant", page_icon="🎓", layout="wide")
st.title("🎓 Domain-Specific RAG Study Assistant")
st.caption("Final Year B.Tech Project • Powered by LangChain, FAISS & Gemini")

@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

embeddings = load_embeddings()

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "chat_log" not in st.session_state:
    st.session_state.chat_log = []

# Sidebar Setup
with st.sidebar:
    st.header("⚙️ Setup & Controls")
    api_key = st.text_input("1. Enter Gemini API Key", type="password", placeholder="AIzaSy...")
    uploaded_files = st.file_uploader("2. Upload Study PDFs", type=["pdf"], accept_multiple_files=True)
    
    if st.button("Build Knowledge Base", type="primary", use_container_width=True):
        if not uploaded_files:
            st.warning("Please upload at least one PDF file.")
        else:
            with st.spinner("Processing PDFs into vector chunks..."):
                start_time = time.time()
                all_docs = []
                for uploaded_file in uploaded_files:
                    temp_path = f"/tmp/{uploaded_file.name}"
                    with open(temp_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())
                    loader = PyPDFLoader(temp_path)
                    docs = loader.load()
                    for d in docs:
                        d.metadata["source_file"] = uploaded_file.name
                    all_docs.extend(docs)
                
                splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
                chunks = splitter.split_documents(all_docs)
                
                if len(chunks) == 0:
                    st.error("0 text chunks found! Your PDF may be a scanned image.")
                else:
                    st.session_state.vector_store = FAISS.from_documents(chunks, embeddings)
                    st.session_state.messages = []
                    st.session_state.chat_log = []
                    elapsed = round(time.time() - start_time, 2)
                    st.success(f"Built in {elapsed}s! ({len(all_docs)} pages → {len(chunks)} chunks)")

    mode = st.radio(
        "3. Answer Format",
        ["Simple Explanation", "Short Exam Answer (2-3 Marks)", "Detailed Answer (10 Marks)"],
        index=2
    )
    
    if st.session_state.chat_log:
        notes_text = "B.TECH RAG STUDY ASSISTANT - REVISION NOTES\n" + "="*50 + "\n\n" + "".join(st.session_state.chat_log)
        st.download_button("📥 Export Revision Notes (.txt)", data=notes_text, file_name="revision_notes.txt", use_container_width=True)

# Main Tabs
tab1, tab2 = st.tabs(["💬 Study & Exam Q&A", "📝 Auto MCQ Quiz Generator"])

with tab1:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if question := st.chat_input("Ask a question from your uploaded PDF notes..."):
        if not api_key.strip():
            st.warning("Please enter your Gemini API Key in the left sidebar first.")
        elif st.session_state.vector_store is None:
            st.warning("Please upload PDFs and click 'Build Knowledge Base' first.")
        else:
            st.session_state.messages.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.markdown(question)

            with st.chat_message("assistant"):
                with st.spinner("Searching notes & generating answer..."):
                    try:
                        start_time = time.time()
                        llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", google_api_key=api_key.strip(), temperature=0.2)
                        
                        if mode == "Short Exam Answer (2-3 Marks)":
                            style = "Give a crisp, bulleted 3-to-4 line definition suitable for a 2-mark university exam question."
                        elif mode == "Detailed Answer (10 Marks)":
                            style = "Give a comprehensive, structured university exam answer with headings, bullet points, advantages/applications, and clear explanation."
                        else:
                            style = "Explain in simple, beginner-friendly language with an easy analogy."

                        system_prompt = (
                            "You are an academic B.Tech study assistant. Answer using ONLY the provided context. "
                            "If not found, say 'I cannot find this information in your uploaded notes.' "
                            f"{style}\n\nContext:\n{{context}}"
                        )
                        prompt = ChatPromptTemplate.from_messages([("system", system_prompt), ("human", "{input}")])
                        retriever = st.session_state.vector_store.as_retriever(search_kwargs={"k": 4})
                        rag_chain = create_retrieval_chain(retriever, create_stuff_documents_chain(llm, prompt))
                        
                        response = rag_chain.invoke({"input": question})
                        answer = response["answer"]
                        latency = round(time.time() - start_time, 2)
                        
                        sources = sorted(set(
                            f"{doc.metadata.get('source_file', 'Doc')} (Page {doc.metadata.get('page', 0) + 1})"
                            for doc in response["context"]
                        ))
                        full_reply = f"{answer}\n\n---\n**📚 Sources:** {', '.join(sources)} | **⚡ Latency:** {latency}s"
                        st.markdown(full_reply)
                        
                        st.session_state.messages.append({"role": "assistant", "content": full_reply})
                        st.session_state.chat_log.append(f"Q: {question}\nA: {answer}\nSources: {', '.join(sources)}\n{'='*50}\n")
                    except Exception as e:
                        st.error(f"Search Error: {str(e)}")

with tab2:
    st.subheader("Generate Practice MCQs from Your Syllabus")
    quiz_topic = st.text_input("Enter Topic or Unit Name (leave blank for general quiz)", placeholder="e.g., Unit 1, Normalization, Neural Networks...")
    if st.button("Generate 5 MCQs", type="primary"):
        if not api_key.strip() or st.session_state.vector_store is None:
            st.warning("Please enter your API key and build the knowledge base in the sidebar first.")
        else:
            with st.spinner("Creating MCQs from your notes..."):
                try:
                    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", google_api_key=api_key.strip(), temperature=0.2)
                    query = quiz_topic.strip() if quiz_topic.strip() else "main concepts definitions architecture"
                    docs = st.session_state.vector_store.similarity_search(query, k=5)
                    context = "\n\n".join([d.page_content for d in docs])
                    prompt = (
                        "Based ONLY on these B.Tech study notes, create a 5-question Multiple Choice Quiz (MCQs) "
                        "with options A, B, C, D, and an Answer Key with 1-line explanations at the bottom.\n\n"
                        f"Notes:\n{context}"
                    )
                    res = llm.invoke(prompt)
                    st.markdown(res.content)
                except Exception as e:
                    st.error(f"Quiz Error: {str(e)}")

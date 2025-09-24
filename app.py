import streamlit as st
from dotenv import load_dotenv
from PyPDF2 import PdfReader
from langchain.text_splitter import CharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationalRetrievalChain
from langchain.prompts import PromptTemplate
from langchain.llms import HuggingFacePipeline
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, pipeline
import os
from htmlTemplates import css, bot_template, user_template

# ---------------- PDF Processing -----------------
def get_pdf_text(pdf_docs):
    text = ""
    for pdf in pdf_docs:
        pdf_reader = PdfReader(pdf)
        for page in pdf_reader.pages:
            page_text = page.extract_text()
            if page_text:
                # Clean weird characters
                page_text = page_text.replace("\n", " ").replace("/", " ")
                text += page_text + " "
    return text

def get_text_chunks(text):
    splitter = CharacterTextSplitter(
        separator="\n",
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )
    return splitter.split_text(text)

# ---------------- Vectorstore -----------------
def get_vectorstore(text_chunks):
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = FAISS.from_texts(texts=text_chunks, embedding=embeddings)
    return vectorstore

# ---------------- Conversation Chain (local model with prompt) -----------------
def get_conversation_chain(vectorstore):
    # Load local model and tokenizer
    tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-small")
    model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-small")
    
    # Create a text-generation pipeline
    pipe = pipeline("text2text-generation", model=model, tokenizer=tokenizer)
    llm = HuggingFacePipeline(pipeline=pipe)
    
    # Memory to store chat history
    memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
    
    # Define a prompt template
    prompt_template = """You are a helpful assistant. 
    Read the following text from a PDF and answer the user's question clearly, in full sentences. 
    Text: {context}
    Question: {question}
    Answer:"""
    prompt = PromptTemplate(
        template=prompt_template,
        input_variables=["context", "question"]
    )
    
    # Create conversational retrieval chain with prompt
    conversation_chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=vectorstore.as_retriever(search_kwargs={"k": 3}),  # top 3 chunks
        memory=memory,
        combine_docs_chain_kwargs={"prompt": prompt}
    )
    return conversation_chain

# ---------------- Handle User Input -----------------
def handle_userinput(user_question):
    if st.session_state.conversation is None:
        st.warning("Please upload PDFs and click 'Process' first.")
        return

    try:
        response = st.session_state.conversation({"question": user_question})
        # LangChain returns dict with 'answer'
        answer_text = response.get("answer", "")
        st.session_state.chat_history.append({"content": answer_text})

        # Display chat
        for i, message in enumerate(st.session_state.chat_history):
            if i % 2 == 0:
                st.write(user_template.replace("{{MSG}}", message["content"]), unsafe_allow_html=True)
            else:
                st.write(bot_template.replace("{{MSG}}", message["content"]), unsafe_allow_html=True)
    except Exception as e:
        st.error(f"Error: {e}")

# ---------------- Main App -----------------
def main():
    st.set_page_config(page_title="Chat with multiple PDFs", page_icon=":books:")
    st.write(css, unsafe_allow_html=True)

    if "conversation" not in st.session_state:
        st.session_state.conversation = None
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    st.header("Chat with multiple PDFs :books:")
    user_question = st.text_input("Ask a question about your documents:")

    if st.session_state.conversation is not None and user_question:
        handle_userinput(user_question)
    else:
        st.info("Upload PDFs and click 'Process' to start chatting.")

    # Sidebar for PDF upload
    with st.sidebar:
        st.subheader("Your documents")
        pdf_docs = st.file_uploader(
            "Upload your PDFs here and click on 'Process'", accept_multiple_files=True
        )
        if st.button("Process"):
            if not pdf_docs:
                st.warning("Please upload at least one PDF file!")
            else:
                with st.spinner("Processing..."):
                    raw_text = get_pdf_text(pdf_docs)
                    text_chunks = get_text_chunks(raw_text)
                    vectorstore = get_vectorstore(text_chunks)
                    st.session_state.conversation = get_conversation_chain(vectorstore)
                    st.success("PDFs processed! You can start asking questions.")

if __name__ == "__main__":
    main()

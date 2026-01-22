import streamlit as st #Build web based user interface to upload pdf and interact with the AI powered QA system.
import faiss #Library for efficient similarity search and clustering of dense vectors.
import numpy as np
import PyPDF2 #Library to read PDF files and extract text.
from langchain_ollama import OllamaLLM
from langchain_huggingface import HuggingFaceEmbeddings#Handles text embeddings using Hugging Face Sentence Transformers.
from langchain_community.vectorstores import FAISS#Provides integratio of FAISS with LangChain for vector storage and retrieval.
from langchain_text_splitters import CharacterTextSplitter

#Load AI Model
llm = OllamaLLM(model="gemma:2b")#Choose any model as per your requirement.

#Create an instance of ollama llm to use the model.
#Load Hugging Face Embeddings
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")#Loads pretrained model converting text into vector representations

#Store and retreive relevant text chunks using FAISS
#Initialize FAISS Vector Databases
index=faiss.IndexFlatL2(384)#Vector dimension for MiniLM,L2 distance is the Euclidean Distance used for similarity search.
vector_store = {}#Dictionary to store document metadata and text chunks.


#Function to extract text from PDF
def extract_text_from_pdf(uploaded_file):
    pdf_reader = PyPDF2.PdfReader(uploaded_file)
    text = ""
    for page in pdf_reader.pages:#Iterate through each page of the PDF and extract text.
        text += page.extract_text()
    return text


#Function to store text in FAISS
def store_in_faiss(text,filename):
    global index,vector_store
    st.write(f"Storing document '{filename}' in FAISS..")

    #Split text into chunks
    splitter=CharacterTextSplitter(chunk_size=500,chunk_overlap=100)
    texts=splitter.split_text(text)#Splits text into smaller chunks of 500 characters with 100 character overlap which ensures no data is lost.

    #Convert text into embeddings
    vectors=embeddings.embed_documents(texts)
    vectors=np.array(vectors,dtype=np.float32)
    #Here,Converts the text chunks into vector representations using the Hugging Face Embeddings model and np.array ensures compatibility with FAISS.

    #Stores in FAISS
    index.add(vectors)
    vector_store[len(vector_store)] = (filename, texts)#Stores the filename and corresponding text chunks in the vector_store dictionary.

    return "Document stored successfully."

#Function to retrieve relevant text chunks and answer user queries
def retreive_and_answer(query):
    global index,vector_store
    
    #Converts query into embedding
    query_vector=np.array(embeddings.embed_query(query),dtype=np.float32).reshape(1,-1)
    #Converts the user query into a vector representation and reshapes it for compatibility with FAISS.

    #Search FAISS
    D,I=index.search(query_vector,k=2)#retrieves the top 2 similar text chunks.

    context=""
    for idx in I[0]:
        if idx in vector_store:
            context+=" ".join(vector_store[idx][1])+"\n\n"
            #Extracts relevant document chunks based on retreived indexes and concatenates them into context strings
        if not context:#No relevant information found
            context="No relevant information found in the documents."
        
        #Ask AI to generate answer
        return llm.invoke(f"Based on the following document context,answer the question:\n\n{context}\n\nQuestion:{query}\nAnswer:")
    
#Streamlit User Interface
st.title("AI Document Reader and Q&A Bot")
st.write("Upload PDF documents and ask questions based on their content.")

#File uploader
uploaded_file = st.file_uploader("Upload a PDF document", type=["pdf"])
if uploaded_file:
    text=extract_text_from_pdf(uploaded_file)
    store_message=store_in_faiss(text,uploaded_file.name)
    st.write(store_message)

#User query input
query=st.text_input("Enter your question:")
if query:
    answer=retreive_and_answer(query)
    st.subheader("Answer:")
    st.write(answer)
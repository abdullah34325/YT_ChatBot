import os
from pathlib import Path
from youtube_transcript_api import YouTubeTranscriptApi , TranscriptsDisabled, NoTranscriptFound,NotTranslatable
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel , RunnablePassthrough, RunnableLambda
from dotenv import load_dotenv
import streamlit as st

load_dotenv()

model = ChatGroq(model="llama-3.1-8b-instant")
str_parser=StrOutputParser()
# This model is stored in my local system but you can also use it directly from HuggingFace by giving model_name='sentence-transformers/all-mpnet-base-v2'
embedding_model=HuggingFaceEmbeddings(model_name='/home/anonymous/Desktop/Learnings/models/all-mpnet-base-v2')

st.title("🎥 YouTube Knowledge Hub")
st.write("An AI assistant to learn from YouTube videos using LangChain 🚀")

# Sidebar for mode selection
mode = st.sidebar.radio(
    "Choose an option:",
    ["Single Video Q&A", "Summarize Video", "Compare Two Videos"]
)
def getget_transcript_in_english(video_id):
   try:
        available_transcripts_list=YouTubeTranscriptApi().list(video_id)
        try:
           my_transcript=available_transcripts_list.find_transcript(['en'])
           transcript_list=my_transcript.fetch().to_raw_data()        
        except NoTranscriptFound :
           my_transcript=list(available_transcripts_list)[0]
            
           try:
              transcript_list=my_transcript.translate('en').fetch().to_raw_data()
           except NotTranslatable :
              #returning No English Translated Script found
              return "No_ETS"
            
        transcript=" ".join(chunks["text"] for chunks in transcript_list)
   except TranscriptsDisabled :
        #returning No Script found
        return "No_S"
   except Exception as e: 
       return f"Error: {e}"
   
   file_path=f"transcripts/{video_id}.txt"
   os.makedirs(os.path.dirname(file_path), exist_ok=True)
   with open(file_path,"w") as f:
       f.write(transcript)
   return transcript

def format_docs(retrieved_context):
    context="\n\n".join( doc.page_content for doc in retrieved_context)
    return context
#Function for first task.
def single_video_QNA(url,question):
    video_id=url.split("v=")[1]
    if '&' in video_id:
        video_id=video_id.split('&')[0]
    try:
        with open(f"transcripts/{video_id}.txt","r") as f:
            script=f.read()
    except FileNotFoundError:
        script=""

    if script=="":
        script = getget_transcript_in_english(video_id)

    if script == "No_ETS":
        return "Sorry! This video has no English subtitles (not translatable)."
    elif script == "No_S":
        return "Sorry! No transcript available for this video!!!"
    elif isinstance(script, str) and script.startswith("Error:"):
        return f"An unexpected {script}"
    else:
        template = PromptTemplate(
    template="""You are a helpful and polite AI assistant.

Your task:
- Use the provided context to answer the user's question.
- If the answer cannot be found in the context, respond only with:
  Sorry, this question is not related to the video content.

Context:
{context}

Question:
{question}

Answer:""",
    input_variables=['context', 'question']

)
        persist_dir = Path(f"chroma_db/{video_id}")
        persist_dir.mkdir(parents=True, exist_ok=True)
        
        # Check if embeddings already exist
        if any(persist_dir.iterdir()):
            # Load existing embeddings
            vector_store = Chroma(persist_directory=str(persist_dir), embedding_function=embedding_model)
        else:
            # Create embeddings and persist
            splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
            chunks = splitter.create_documents([script])
            vector_store = Chroma.from_documents(chunks, embedding_model, persist_directory=str(persist_dir))
            vector_store.persist()
        
        # Create retriever
        retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={'k': 4})

        #The below bracketed code was used before adding persistence to Chroma DB
        # {splitter=RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=200)
        # chunks=splitter.create_documents([script])
        # vector_store=FAISS.from_documents(chunks , embedding_model)
        # retriever=vector_store.as_retriever(search_type="similarity",search_kwargs={'k':4})}
        parallel_chain=RunnableParallel({
            'context': retriever | RunnableLambda(format_docs),
            'question':RunnablePassthrough()
        })
        final_chain=parallel_chain | template | model | str_parser
        result=final_chain.invoke(question)
        return result

# Handling long scripts by chunking and summarizing each chunk, then summarizing the summaries.
def chunk_text(text, chunk_size=3000):
            words = text.split()
            for i in range(0, len(words), chunk_size):
                yield " ".join(words[i:i+chunk_size])

def summarize_video(url):
    video_id=url.split("v=")[1]
    if '&' in video_id:
        video_id=video_id.split('&')[0]

    script = getget_transcript_in_english(video_id)

    if script == "No_ETS":
        return "Sorry! This video has no English subtitles (not translatable)."
    elif script == "No_S":
        return "Sorry! No transcript available for this video!!!"
    elif isinstance(script, str) and script.startswith("Error:"):
        return f"An unexpected {script}"
    else:
        return summarize(script)

def summarize(script):

        template = PromptTemplate(
    template="""You are a helpful and polite AI assistant.
Your task:
- Use the provided context and summarize it in few lines with the clear and full meanings of the content.
Context:
{context}
Answer:""",
    input_variables=['context']
)       

        final_chain=template | model | str_parser
        if len(script) <= 3000:
            summary=final_chain.invoke({'context':script})
            return summary
        else:
            chunks = list(chunk_text(script, chunk_size=3000))
            summaries = [final_chain.invoke({'context': c}) for c in chunks]
            final_summary = final_chain.invoke({'context': " ".join(summaries)})
            return final_summary

def compare_two_videos(url1,url2):
    video_1_id=url1.split("v=")[1]
    if '&' in video_1_id:
        video_1_id=video_1_id.split('&')[0]    
    video_2_id=url2.split("v=")[1]
    if '&' in video_2_id:
        video_2_id=video_2_id.split('&')[0]
    file_path_1=f"transcripts/{video_1_id}.txt"
    file_path_2=f"transcripts/{video_2_id}.txt"
    try:
        with open(file_path_1,"r") as f:
            script1=f.read()
            found1=True
    except FileNotFoundError:
        script1=""
        found1=False
    try:
        with open(file_path_2,"r") as f:
            script2=f.read()
            found2=True
    except FileNotFoundError:
        script2=""
        found2=False
    if script1=="":
        script1=getget_transcript_in_english(video_1_id)
    if script2=="":
        script2=getget_transcript_in_english(video_2_id)
    if script1 == "No_ETS":
        return "Sorry! First video has no English subtitles (not translatable)."
    if script2 == "No_ETS":
        return "Sorry! Second video has no English subtitles (not translatable)."
    elif script1 == "No_S":
        return "Sorry! No transcript available for first video!!!"
    elif script2 == "No_S":
        return "Sorry! No transcript available for second video!!!"
    elif isinstance(script1, str) and script1.startswith("Error:"):
        return f"An unexpected error while fetching first video: \n {script1}"
    elif isinstance(script2, str) and script2.startswith("Error:"):
        return f"An unexpected error while fetching second video: \n {script2}"
    else:
        os.makedirs(os.path.dirname(file_path_1), exist_ok=True)
        os.makedirs(os.path.dirname(file_path_2), exist_ok=True)
        
        if not found1:
            with open(file_path_1,"w") as f:
                f.write(script1)
        if not found2:
            with open(file_path_2,"w") as f:
                f.write(script2)
        template = PromptTemplate(
    template="""You are a helpful and polite AI assistant.


Your task:
- Use these 2 youtube videos's Scripts and compare them which points are different.
- If no difference is found then just say "No difference in these videos and the content is same in both videos" and nothing else..


Video 1:
{video_1}
Video 2:
{video_2}



Answer:""",
    input_variables=['context']
)
        final_chain=template | model | str_parser

        if len(script1) > 3000:
            chunks1 = list(chunk_text(script1, chunk_size=1500))
            summaries1 = [summarize(c) for c in chunks1]
            script1 = " ".join(summaries1)
        if len(script2) > 3000:
            chunks2 = list(chunk_text(script2, chunk_size=1500))
            summaries2 = [summarize(c) for c in chunks2]
            script2 = " ".join(summaries2)

        result=final_chain.invoke({'video_1':script1,'video_2':script2})
    return result

if mode == "Single Video Q&A":
    url = st.text_input("Enter YouTube Video URL")
    question = st.text_input("Ask a question about the video")

    if st.button("Get Answer"):
        if question.strip() == "":
            st.write("Please enter a valid question.")
        elif len(question) < 5:
            st.write("Please enter a more detailed question.")
        elif len(question) > 200:
            st.write("Your question is too long. Please limit it to 200 characters.")
        else:
            result=single_video_QNA(url,question)
            st.write(result)

elif mode == "Summarize Video":
    url = st.text_input("Enter YouTube Video URL")
    if st.button("Summarize"):
        result=summarize_video(url)
        st.write("Summary:")
        st.write(result)


elif mode == "Compare Two Videos":
    url1 = st.text_input("Enter first YouTube Video URL")
    url2 = st.text_input("Enter second YouTube Video URL")
    # topic = st.text_input("What should I compare? (e.g., 'AI safety')")
    if st.button("Compare"):
        result=compare_two_videos(url1,url2)
        st.write("Comparison")
        st.write(result)


# parser=StrOutputParser()
# model = ChatGroq(model="llama-3.1-8b-instant")







# https://www.youtube.com/watch?v=QThz1B8SHmc
# https://www.youtube.com/watch?v=LPZh9BOjkQs
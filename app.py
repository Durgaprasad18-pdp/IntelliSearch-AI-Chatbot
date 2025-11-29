import time
import warnings
import streamlit as st
from main import run_conversation
from langchain.memory.chat_message_histories import StreamlitChatMessageHistory


# Suppress warnings to ensure clean output
warnings.filterwarnings("ignore")

# Streamlit app setup
st.sidebar.title("Upload your PDF to get answers")

# File uploader for PDF documents
uploaded_file = st.sidebar.file_uploader(
    "Upload a PDF file for analysis", 
    type=["pdf"], 
    help="Upload a PDF document to enable question-answering (Work in Progress)"
)

# Notify users if the upload functionality is under development
if uploaded_file is not None:
    st.warning("The upload file functionality is still under development. Please check back later!")

# Main app interface setup
st.title("InfoBridge")
st.write("Ask questions, explore insights, and engage in meaningful conversations.")

# Initialize message history to keep track of conversation
msgs = StreamlitChatMessageHistory(key="special_app_key")

# Display previous messages (if any)
for msg in msgs.messages:
    st.chat_message(msg.type).write(msg.content)

async def handle_chat_input(prompt):
    """
    Handles user input and generates a response from the AI model.
    
    Args:
        prompt (str): The question or statement entered by the user.

    This function handles the conversation flow, including:
    - Displaying user input in the chat
    - Fetching a response from the AI model
    - Displaying the AI's response in the chat
    - Measuring and displaying response time
    """
    start_time = time.time()  # Record start time for response time tracking
    
    # Display user input in the chat
    st.chat_message("human").write(prompt)
    msgs.add_user_message(prompt)  # Add user input to message history

    with st.spinner("Waiting for the AI's response..."):
        # Process the conversation using the provided prompt
        response_text = await run_conversation(prompt)
        
        # Check if a valid response was received and display it
        if response_text:
            msgs.add_ai_message(response_text)
            st.chat_message("ai").write(response_text)
        else:
            st.error("No valid response received from the AI.")
    
    # Measure and display response time
    end_time = time.time()
    st.write(f"Response time: {end_time - start_time:.2f} seconds")

# Allow user to input a question and handle the response asynchronously
if prompt := st.chat_input("Type your question here..."):
    import asyncio
    asyncio.run(handle_chat_input(prompt))

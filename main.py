import os
import json
import settings
from groq import Groq
from langchain_community.vectorstores import FAISS
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.embeddings import HuggingFaceEmbeddings

# Initialize Groq client
client = Groq(api_key=settings.GROQ_API_KEY)
MODEL = settings.GROQ_MODEL_NAME

async def chitchat_response(question):
    """
    Respond to conversational input such as greetings or casual talk.
    
    Args:
        question (str): User's conversational input (e.g., greetings, small talk)
    
    Returns:
        str: AI's response to the conversational input
    """
    try:
        chat_completion = client.chat.completions.create(
            messages=[
                {"role": "system", 
                 "content": "You are a helpful, friendly, and engaging conversational assistant. "
                            "Respond naturally and provide informative but concise responses. Keep responses short."},
                {"role": "user", "content": question},
            ],
            model=MODEL,
            temperature=0  # Add creativity to chitchat
        )
        return chat_completion.choices[0].message.content
    except Exception as e:
        return f"I apologize, but I encountered an error while processing your message: {str(e)}"

async def custom_doc_answer(question):
    """
    Answer questions related to custom uploaded documents (e.g., Merit list).
    
    Args:
        question (str): User's question about the document
    
    Returns:
        str: Answer based on the document's content
    """
    try:
        embed = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        vector_db = r"Doc_db"
        new_db = FAISS.load_local(vector_db, embeddings=embed, allow_dangerous_deserialization=True)
        docs = new_db.similarity_search(question)
        context = " ".join([d.page_content for d in docs[:4]])  # Extract context from the most relevant documents
        user_input = f"Here is the context: {context}\nAnd here is the user question: {question}"

        chat_completion = client.chat.completions.create(
            messages=[
                {"role": "system", "content": "You are a conversational assistant answering user questions using provided context."},
                {"role": "user", "content": user_input},
            ],
            model=MODEL,
        )
        response = chat_completion.choices[0].message.content
        return response
    except Exception as e:
        return f"Error in custom_doc_answer: {str(e)}"

async def search_web(question):
    """
    Search the web for the latest information not available in custom documents.
    
    Args:
        question (str): Search query to look for answers online
    
    Returns:
        str: Web search results based on the query
    """
    try:
        search = DuckDuckGoSearchRun()
        return search.invoke(question)
    except Exception as e:
        return f"Web search failed: {str(e)}"

# Define available tools for function calling
tools = [
    {
        "type": "function",
        "function": {
            "name": "chitchat_response",
            "description": "Handle conversational inputs like greetings (e.g., hi, hello, gn)",
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                        "description": "Conversational input to respond to",
                    }
                },
                "required": ["question"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "custom_doc_answer",
            "description": "Answer questions about Merit list",
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                        "description": "Question about the Merit list",
                    }
                },
                "required": ["question"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_web",
            "description": "Search the web for the latest information",
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                        "description": "Search query for web information",
                    }
                },
                "required": ["question"],
            },
        },
    },
]

async def run_conversation(user_prompt):
    """
    Execute a conversation with the language model, handling function calls 
    and retrieving additional data as needed.
    
    Args:
        user_prompt (str): User's input message
    
    Returns:
        str: AI's response to the user's input
    """
    try:
        # Initial system message and user prompt
        messages = [
            {
                "role": "system",
                "content": "You are an intelligent AI assistant that can use multiple tools to provide comprehensive and accurate responses.",
            },
            {"role": "user", "content": user_prompt},
        ]

        # Get initial tool selection response
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=tools,
            tool_choice="auto",
            max_tokens=4096,
            temperature=0,  # Keep focused responses
        )

        response_message = response.choices[0].message
        tool_calls = response_message.tool_calls

        # Process tools if any are called
        if tool_calls:
            messages.append(response_message)

            # Define available functions with context
            available_functions = {
                "chitchat_response": chitchat_response,
                "custom_doc_answer": lambda question: custom_doc_answer(question),
                "search_web": search_web,
            }

            # Process each tool call
            for tool_call in tool_calls:
                function_name = tool_call.function.name
                function_to_call = available_functions[function_name]
                function_args = json.loads(tool_call.function.arguments)
                function_response = await function_to_call(**function_args)

                # Add response from tool/function to messages
                messages.append(
                    {
                        "tool_call_id": tool_call.id,
                        "role": "tool",
                        "name": function_name,
                        "content": function_response,
                    }
                )

            # Get final response after tool calls
            second_response = client.chat.completions.create(
                model=MODEL,
                messages=messages
            )
            final_response = second_response.choices[0].message.content
        
        # If no tools are called, just return the model's response
        else:
            response = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                max_tokens=4096
            )
            messages.append(response_message)
            final_response = response.choices[0].message.content

        return final_response

    except Exception as e:
        return f"An unexpected error occurred while processing your request: {str(e)}"

from groq import Groq
import settings
from tempfile import NamedTemporaryFile
from langchain_community.vectorstores import FAISS
from langchain.document_loaders import PyPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings


client = Groq(api_key=settings.GROQ_API_KEY)
MODEL = settings.GROQ_MODEL_NAME



def save_uploaded_file(uploaded_file):
    """
    Saves the uploaded file to a temporary location and returns the path.

    Args:
        uploaded_file: The file object to be saved.

    Returns:
        str: The path to the saved temporary file.

    Raises:
        RuntimeError: If there is an error saving the file.
    """
    try:
        with NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
            temp_file.write(uploaded_file.read())
            temp_file_path = temp_file.name
        return temp_file_path
    except Exception as e:
        raise RuntimeError(f"Error saving uploaded file: {str(e)}")

def preprocess_and_setup_retrieval(uploaded_file):
    """
    Preprocesses an uploaded PDF, extracts text, and creates a vector database for use in a QA chain.

    Args:
        uploaded_file: The file object to be processed.

    Returns:
        FAISS: A vector database containing the document's embeddings.

    Raises:
        ValueError: If no file is uploaded.
        RuntimeError: If there is an error during preprocessing or database creation.
    """
    try:
        if uploaded_file is not None:
            temp_file_path = save_uploaded_file(uploaded_file)

            loader = PyPDFLoader(temp_file_path)
            pages = loader.load_and_split()

            embed = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
            vector_db = FAISS.from_documents(pages, embed)

            vector_db.save_local("Doc_db")
            return vector_db
        else:
            raise ValueError("No file uploaded")
    except Exception as e:
        raise RuntimeError(f"Error during document preprocessing: {str(e)}")

def main():
    """
    Main function to load and process a PDF file, creating a vector database.

    Reads the file from a specified path, processes it, and creates the vector database.
    """
    uploaded_file_path = r'C:\Users\ADMIN\Desktop\Chatbot\C.G.B.12thSCMeritList16-17.pdf'
    try:
        with open(uploaded_file_path, 'rb') as uploaded_file:
            vector_db = preprocess_and_setup_retrieval(uploaded_file)
    except Exception as e:
        print(f"An error occurred: {str(e)}")

if __name__ == "__main__":
    main()

import os
import sys
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv

# Load environment variables from your .env file
load_dotenv(dotenv_path=r"C:\Users\Patel\OneDrive\Desktop\RAG\.env")

def get_model():
    """
    Initialize and return a ChatHuggingFace model wrapping a HuggingFaceEndpoint.
    Requires the HUGGINGFACEHUB_API_TOKEN environment variable to be set.
    """
    api_token = os.getenv("HUGGINGFACEHUB_API_TOKEN")
    if not api_token:
        raise ValueError("HUGGINGFACEHUB_API_TOKEN is not set in environment variables")

    # Setup the HuggingFaceEndpoint with your desired model and task
    endpoint = HuggingFaceEndpoint(
        repo_id="meta-llama/Llama-3.1-8B-Instruct",
        task="text-generation",
        huggingfacehub_api_token=api_token,
    )
    
    # Wrap the endpoint into a ChatHuggingFace instance
    llm = ChatHuggingFace(llm=endpoint)
    return llm

def ask_model():
    """
    Returns the ChatHuggingFace LLM instance.
    Call this function to get your model ready to generate answers.
    """
    return get_model()

if __name__ == "__main__":
    # Quick test to verify if model loads correctly
    model = get_model()
    prompt = "Hello, how are you?"
    response = model.invoke([{"role": "user", "content": prompt}])
    print(f"Response:\n{response.content}")

"""
Stock Exchange Q&A Chatbot using LangChain and Groq LLaMA 3.3 70B

Prerequisites:
pip install langchain-groq langchain-core

Get your Groq API key from: https://console.groq.com/keys
"""

import os
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, SystemMessage
from dotenv import load_dotenv
import os

# Load environment variables
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    print("Error: Groq API key not found in .env")
    exit(1)

# Configuration
 #GROQ_API_KEY = "Groq API key"  # Replace with your actual API key

# Initialize the LLaMA 3.3 70B model via Groq
llm = ChatGroq(
    groq_api_key=GROQ_API_KEY,
    model_name="llama-3.3-70b-versatile",
    temperature=0.7,
    max_tokens=1024
)

# Define the system prompt for stock exchange expertise
system_prompt = """You are an expert financial advisor specializing in stock exchanges and equity markets. 
Your knowledge covers:
- Stock market operations and mechanics
- Trading strategies and investment principles
- Market indices (S&P 500, NASDAQ, DOW, etc.)
- Stock valuation and analysis
- Market trends and economic indicators
- Risk management and portfolio diversification
- IPOs, dividends, and corporate actions

Provide clear, accurate, and educational responses about stock exchange topics. 
If you're unsure about current market data, acknowledge it and provide general principles instead."""

# Create a prompt template
prompt_template = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{question}")
])

def ask_question(question):
    """
    Send a question to the chatbot and get a response
    """
    try:
        # Format the prompt
        formatted_prompt = prompt_template.format_messages(question=question)
        
        # Get response from the model
        response = llm.invoke(formatted_prompt)
        
        return response.content
    
    except Exception as e:
        return f"Error: {str(e)}"

def main():
    """
    Main chatbot loop
    """
    print("=" * 60)
    print("Stock Exchange Q&A Chatbot")
    print("Powered by LangChain + Groq (LLaMA 3.3 70B)")
    print("=" * 60)
    print("\nAsk me anything about stock exchanges!")
    print("Type 'quit', 'exit', or 'bye' to end the conversation.\n")
    
    while True:
        # Get user input
        user_input = input("You: ").strip()
        
        # Check for exit commands
        if user_input.lower() in ['quit', 'exit', 'bye']:
            print("\nThank you for using the Stock Exchange Chatbot. Happy investing!")
            break
        
        # Skip empty inputs
        if not user_input:
            continue
        
        # Get and display response
        print("\nChatbot: ", end="")
        response = ask_question(user_input)
        print(response)
        print()

if __name__ == "__main__":
    # Example usage
    print("Testing the chatbot with example questions...\n")
    
    # Example questions
    example_questions = [
        "What is a stock exchange?",
        "How do I start investing in stocks?",
        "What's the difference between NYSE and NASDAQ?"
    ]
    
    for q in example_questions:
        print(f"Q: {q}")
        print(f"A: {ask_question(q)}\n")
        print("-" * 60 + "\n")
    
    # Start interactive mode
    print("\nStarting interactive mode...\n")
    main()
# Import the module used to load Python packages
import importlib

# Package names and their Python import names
packages = {
    "Streamlit": "streamlit",
    "Requests": "requests",
    "FastAPI": "fastapi",
    "Uvicorn": "uvicorn",
    "Python Multipart": "python_multipart",
    "Python Dotenv": "dotenv",
    "Pydantic": "pydantic",
    "OpenAI": "openai",
    "LangChain": "langchain",
    "LangChain OpenAI": "langchain_openai",
    "LangChain Community": "langchain_community",
    "LangChain Text Splitters": "langchain_text_splitters",
    "PyMuPDF": "pymupdf",
    "FAISS": "faiss",
    "BM25": "rank_bm25",
    "Tiktoken": "tiktoken",
    "NumPy": "numpy"
}

# Initialize counters
passed = 0
failed = 0

print("=" * 55)
print("GENAI RAG - PACKAGE VALIDATION")
print("=" * 55)

# Check each package one by one
for package_name, import_name in packages.items():

    try:
        # Try importing the package
        importlib.import_module(import_name)

        print(f"[PASS] {package_name}")
        passed += 1

    except Exception as error:
        # Display an error if the package cannot be imported
        print(f"[FAIL] {package_name}: {error}")
        failed += 1

# Display the final validation summary
print("=" * 55)
print(f"Total Packages : {len(packages)}")
print(f"Passed         : {passed}")
print(f"Failed         : {failed}")
print("=" * 55)

# Display the final result
if failed == 0:
    print("SUCCESS: All packages imported successfully!")
else:
    print("WARNING: Please check the failed packages.")
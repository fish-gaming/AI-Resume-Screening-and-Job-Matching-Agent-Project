# AI Resume Screening and Job Matching Using Ollama and ChromaDB

An intelligent resume screening and job-matcher application built with Python, Hugging Face embeddings, ChromaDB, Ollama, and Streamlit.

## Description

The system uses retrieval augmented generation to pull facts from documents and databases for its response. It does this in a 2 stage process. 

Stage 1: Find the most relevant passages from your documents and create a searchable vector database. (resume_processor.py, vector_store.py)
    Resume PDF Files -> Extract PDF Text -> Clean and Split Text -> Generate Embeddings -> Store in ChromaDB -> Resume Vector Database

Stage 2: Feed those passages as context to the LLM so it can answer accurately. (vector_store.py, matcher_agent.py)
User / Recruiter -> Job Description or Question -> Generate Query Embedding -> Search ChromaDB -> Retrieve Relevant Passages -> Construct LLM Prompt -> Ollama LLM -> Generate Explanation -> Display Matching Evidence

Using a Streamlit web application (app.py), you can submit resumes, provide a job description, or submit natural language queries. Resume sections are identified through semantic similarity analysis. A local Ollama large language model (matcher_agent.py) is then used to analyse and describe how these resume sections meet the job criteria. 

An automatic assessment tool has also been made (experiments.py) to assess the applications performance at resume searching, analyze the impact of text chunk size, and investigate how the application handles unanswerable questions.


## Getting Started


### Dependencies

* **Operating System:** Windows 10/11, Untested on macOS and Linux
* **Python:** Python 3.10 or higher
* **Ollama:** Installed locally to run the LLM
  * **Default Model:** qwen3:4b-instruct 
  * **Optional Model:** qwen3:8b
* **Python Libraries:** Listed in requirements.txt, includes streamlit, chromadb, pypdf, langchain-huggingface / sentence-transformers, and ollama
* **Embedding Model:** Hugging Face (sentence-transformers/all-MiniLM-L6-v2) is downloaded automatically on first run.


### Installing

1. Clone or download the project repository to your local machine:

   ```bash
   git clone <your-repository-url>
   cd <your-project-folder>
   ```

2. (Optional) Create and activate a virtual environment:

   ```bash
   python -m venv venv
   venv\Scripts\activate
   ```

3. Install the required Python dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Install [Ollama](https://ollama.com/) and pull the default LLM model:

   ```bash
   ollama pull qwen3:4b-instruct
   ```

   ### qwen3:8b does work, but it took such a long time that I made qwen3:4b-instruct the main model, and qwen3:8b an optional one

   ```bash
   ollama pull qwen3:8b
   ```

### Executing program

1. **Start the Ollama server**:

   ```bash
   ollama serve
   ```

2. **Start the Streamlit application** from the project root directory:

   ```bash
   streamlit run app.py
   ```

3. **Create the Vector Database:**

   * Open the local URL displayed in your terminal.
   * In the sidebar, confirm your selected Ollama model (qwen3:4b-instruct is selected by default).
   * Upload your fictional candidate resume PDFs (at least 8 resumes with unique candidate identifiers).
   * Click the button to process the PDFs, chunk the text, generate embeddings, and build the ChromaDB vector database.

4. **Search and Match Candidates:**

   * Enter a job description or a natural-language question into the interface.
   * Click search to view retrieved candidate profiles, resume filenames and page numbers, and LLM explanations.
   * Use the chat interface for follow-up questions or reset the conversation as needed.

5. **(Optional) Run the Evaluation Experiments:** To run the automated experiments of retrieval accuracy, chunk size comparison, and unsupported-information tests using DEFAULT_LLM_MODEL:

   ```bash
   python experiments.py
   ```

## Help
* **First-Run Delay:** The first run will download the Hugging Face embedding model (sentence-transformers/all-MiniLM-L6-v2). Subsequent runs will load it from local cache.

## Authors

* \[James Garvey\]
  * \[james.donald.garvey@gmail.com / [GitHub Profile](https://github.com/fish-gaming)\]


## AI Disclosure

AI was used for explaining concepts and debugging purposes in this project. 

## Version History

* 0.2
  * Updated default Ollama model to qwen3:4b-instruct because qwen3:8b was torturing my laptop, qwen3:8b is still available as an optional sidebar selection.
  * Added automated evaluation script (experiments.py).
  * Added error handling for empty documents and extraction errors
* 0.1
  * Initial Release: PDF processing, text chunking, Hugging Face embeddings, ChromaDB storage, Ollama LLM explanations , and Streamlit UI (app.py).

## License

This project is licensed under the [NAME HERE] License - see the LICENSE.md file for details

## Acknowledgments

* Course: Introduction to Artificial Intelligence.
* [Ollama](https://ollama.com/) for local LLM inference
* [ChromaDB](https://www.trychroma.com/) for vector storage and semantic search
* [Hugging Face](https://huggingface.co/) for the embedding model (sentence-transformers/all-MiniLM-L6-v2)
* [Streamlit](https://streamlit.io/) for the interactive web interface

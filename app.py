# streamlit user interface connecting resume_processor.py, vector_store.py,
# and matcher_agent.py for uploading resumes, building chroma, matching
# job descriptions, and asking follow up questions


# ============================================================
# 
# ============================================================

import streamlit as st

from matcher_agent import (
    DEFAULT_LLM_MODEL,
    answer_followup_question,
    match_job_description,
)
from resume_processor import chunk_documents, load_uploaded_pdfs
from vector_store import (
    DEFAULT_EMBED_MODEL,
    DEFAULT_PERSIST_DIR,
    build_vector_store,
    get_collection_stats,
    get_embeddings,
)

st.title("AI Resume Screening and Job Matching Agent")

# ============================================================
# Configuration
# ============================================================

st.set_page_config(
    page_title="AI Resume Screening and Job Matching Agent",
    layout="wide",
)

# Default sample job description 
SAMPLE_JOB_DESCRIPTION = """Job Title: Junior Artificial Intelligence Developer

The company is looking for a junior AI developer with knowledge of Python programming, machine learning, and database systems.

Preferred qualifications:
- Python programming
- Understanding of machine learning algorithms
- Experience with PyTorch or TensorFlow
- Knowledge of SQL databases
- Familiarity with natural language processing
- Experience with Git
- Ability to work on software development projects
"""


# ============================================================
# Session state
# ============================================================

# keep the vector database, matching result, and chat history across reruns
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "jd_result" not in st.session_state:
    st.session_state.jd_result = None

if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = []



# ============================================================
# Sidebar 
# ============================================================

with st.sidebar:

    st.header("Settings")

    llm_model = st.selectbox(
        "Ollama Model",
        [DEFAULT_LLM_MODEL, "qwen3:8b"],
        index=0,
        help="qwen3:4b-instruct runs faster locally; qwen3:8b is heavier and can take several minutes.",
    )

    st.caption(f"Embedding model: {DEFAULT_EMBED_MODEL}")

    st.divider()

    st.subheader("Chunking and Search Settings")

    chunk_size = st.slider(
        "Chunk size",
        min_value=50,
        max_value=400,
        value=150,
        step=25,
    )

    chunk_overlap = st.slider(
        "Chunk overlap",
        min_value=0,
        max_value=100,
        value=30,
        step=5,
    )

    top_k = st.slider(
        "top_k retrieval depth",
        min_value=1,
        max_value=10,
        value=5,
        step=1,
    )

    st.caption(
        "Chunk overlap helps preserve skills and sentences that appear "
        "near chunk boundaries."
    )


# ============================================================
#  Upload Resumes
# ============================================================

st.header("1. Upload Resumes")

uploaded_files = st.file_uploader(
    "Upload fictional resume PDFs",
    type=["pdf"],
    accept_multiple_files=True,
)


if uploaded_files:
    total_size = 0
    for uploaded_file in uploaded_files:
        total_size = total_size + len(uploaded_file.getvalue())

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Uploaded PDFs", len(uploaded_files))

    with col2:
        st.metric("Total Size", f"{total_size / 1024:.1f} KB")


# ============================================================
# Process Resumes and Build Vector Database
# ============================================================

st.header("2. Process Resumes and Build Vector Database")

build_button = st.button(
    "Process Resumes and Build Vector Database",
    type="primary",
    use_container_width=True,
)

if build_button:

    if not uploaded_files:
        st.error("Please upload at least one PDF resume first.")

    elif chunk_overlap >= chunk_size:
        st.error("Chunk overlap must be smaller than chunk size.")

    else:
        try:
            with st.spinner("Extracting PDFs, splitting chunks, and building ChromaDB..."): 
                pages, errors = load_uploaded_pdfs(uploaded_files) # # read and clean text from every uploaded PDF

                for err in errors:
                    st.warning(err)

                if not pages:
                    st.error("No readable text could be extracted from the uploaded PDFs.")
                else:
                    chunks = chunk_documents( # split pages into overlapping chunks without mixing candidates
                        pages,
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap,
                    )

                    embeddings = get_embeddings() # generate huggingface embeddings and store them in chromadb
                    store = build_vector_store(
                        chunks=chunks,
                        embeddings=embeddings,
                        persist_directory=DEFAULT_PERSIST_DIR,
                        reset=True,
                    )

                    st.session_state.vector_store = store # save the new vector store and clear old results from previous runs
                    st.session_state.jd_result = None
                    st.session_state.chat_messages = []

                    st.success("Vector database built successfully.")

        except Exception as e:
            st.error(f"Failed to build vector database: {e}")

if st.session_state.vector_store is not None: # show chromadb collection stats once the database is built
    stats = get_collection_stats(st.session_state.vector_store)

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Indexed Candidates", len(stats["candidate_ids"]))

    with col2:
        st.metric("Stored Chunks", stats["total_chunks"])

    with st.expander("View ChromaDB Collection"):
        candidate_ids = stats["candidate_ids"]
        sources = stats["sources"]
        for i in range(len(candidate_ids)):
            st.write(f"- {candidate_ids[i]} ({sources[i]})")


# ============================================================
# Job Matching and Follow Up Questions
# ============================================================

st.divider()

st.header("3. Job Matching and Follow Up Questions")

tab1, tab2 = st.tabs(
    [
        "Job Description Matching",
        "Follow Up QandA Chat",
    ]
)


# ------------------------------------------------------------
# Job Description Matching
# ------------------------------------------------------------

with tab1:

    st.subheader("Enter Job Description")

    job_description = st.text_area(
        "Job Description",
        value=SAMPLE_JOB_DESCRIPTION,
        height=220,
        placeholder="Paste a job description here...",
    )

    match_button = st.button(
        "Search Relevant Qualifications",
        type="primary",
        use_container_width=True,
    )

    if match_button:

        if st.session_state.vector_store is None:
            st.warning("Please upload resumes and build the vector database in Section 2 first.")

        elif not job_description.strip():
            st.warning("Please enter a job description before searching.")

        else:
            try:
                with st.spinner("Extracting requirements, searching ChromaDB, and generating explanation..."):
                    st.session_state.jd_result = match_job_description(
                        vector_store=st.session_state.vector_store,
                        job_description=job_description,
                        top_k=top_k,
                        model=llm_model,
                    )
            except Exception as e:
                st.error(f"Job matching failed: {e}")

    jd_result = st.session_state.jd_result # display job matching results if you can

    if jd_result:

        st.divider()

        st.subheader("Extracted Technical Requirements")
        for req in jd_result["requirements"]:
            st.write(f"- {req}")

        st.subheader("LLM Evidence-Based Explanation")
        st.markdown(jd_result["explanation"])

        st.subheader("Retrieved Candidate Profiles and Source Passages")

        grouped_candidates = jd_result["grouped_candidates"]

        if not grouped_candidates:
            st.info("No matching resume passages were retrieved.")
        else:
            st.caption(
                "Candidates are ordered by closest embedding distance. "
                "Distance reflects text similarity only, not a hiring score."
            )

            for candidate_id, info in grouped_candidates.items():
                passage_count = len(info["passages"])
                label = (
                    f"{candidate_id} - {info['source']} "
                    f"(Best Distance: {info['best_distance']:.4f}, {passage_count} passage(s))"
                )

                with st.expander(label):
                    for index, passage in enumerate(info["passages"], start=1):
                        st.markdown(
                            f"**Passage {index}** | Source: `{passage['source']}` | "
                            f"Page: `{passage['page']}` | Distance: `{passage['distance']:.4f}`"
                        )
                        st.write(passage["content"])
                        if index < passage_count:
                            st.divider()


# ------------------------------------------------------------
# Follow Up QandA Chat
# ------------------------------------------------------------

with tab2:

    st.subheader("Ask Follow Up Questions About Candidates")

    user_question = st.text_input(
        "Ask a question about candidate qualifications",
        placeholder="Type a question and click Ask Question.",
    )

    col1, col2 = st.columns(2)

    with col1:
        ask_button = st.button(
            "Ask Question",
            type="primary",
            use_container_width=True,
        )

    with col2:
        reset_button = st.button(
            "Reset Conversation",
            use_container_width=True,
        )

    if reset_button:
        st.session_state.chat_messages = []
        st.success("Conversation cleared.")

    if ask_button:

        cleaned_question = user_question.strip()

        if st.session_state.vector_store is None:
            st.warning("Please upload resumes and build the vector database in Section 2 first.")

        elif not cleaned_question:
            st.warning("Please enter a question before asking.")

        else:
            try:
                with st.spinner("Searching resumes and generating answer..."):
                    response = answer_followup_question(
                        vector_store=st.session_state.vector_store,
                        question=cleaned_question,
                        chat_history=st.session_state.chat_messages, # pass existing chat history before appending the new turn
                        top_k=top_k,
                        model=llm_model,
                    )

                    st.session_state.chat_messages.append(
                        {"role": "user", "content": cleaned_question}
                    )
                    st.session_state.chat_messages.append(
                        {
                            "role": "assistant",
                            "content": response["answer"],
                            "grouped_candidates": response["grouped_candidates"],
                        }
                    )
            except Exception as e:
                st.error(f"Could not generate answer: {e}")

    st.divider()

    st.subheader("Conversation History")

    if not st.session_state.chat_messages:
        st.info("No questions asked yet. Enter a question above to start.")
    else:
        for msg in st.session_state.chat_messages:

            if msg["role"] == "user":
                st.markdown(f"**Recruiter:** {msg['content']}")

            else:
                st.markdown(f"**Assistant:**\n\n{msg['content']}")

                grouped_candidates = msg.get("grouped_candidates")
                if grouped_candidates:
                    # Single flat expander (avoids Streamlit's nested-expander error)
                    with st.expander("View Supporting Resume Passages"):
                        for candidate_id, info in grouped_candidates.items():
                            st.markdown(
                                f"**{candidate_id}** ({info['source']} | "
                                f"Best Distance: `{info['best_distance']:.4f}`)"
                            )
                            for index, passage in enumerate(info["passages"], start=1):
                                st.markdown(
                                    f"Passage {index} | Source: `{passage['source']}` | "
                                    f"Page: `{passage['page']}` | Distance: `{passage['distance']:.4f}`"
                                )
                                st.write(passage["content"])
                            st.divider()

            st.divider()

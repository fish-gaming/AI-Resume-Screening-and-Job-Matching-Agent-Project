# reading PDFs from either disk or Streamlit, cleaning text, catching unreadable/empty files, 
# preserving metadata, and splitting pages into overlapping chunks without mixing candidates.

# put comments all along the program to make it easier to present and show what is going on.

import io
from pathlib import Path

from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

# errors.append(f"{file_name}: ")

# extract cleaned and non-empty pages from PdfReader into Document objects
def extract_pages(reader, source_name, candidate_id): # returns documents
    documents = []

    for page_number, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or "" # splits into lines, strips whitespace, drops empty lines, and rejoins with \n

        lines = []
        for line in raw_text.splitlines():  
            cleaned_line = line.strip()
            if cleaned_line:
                lines.append(cleaned_line)
        cleaned_text = "\n".join(lines)

        if not cleaned_text:
            continue

        doc = Document( # creates a dictionary with the name, candidate id, and page so the ai can reference it later
            page_content=cleaned_text,
            metadata={                  
                "source": source_name,
                "candidate_id": candidate_id,
                "page": page_number,
            },
        )
        documents.append(doc)

    return documents


# load one pdf or a folder of pdfs from disk for experiments
def load_pdfs_from_folder(source_path): # returns (documents, errors)
    path = Path(source_path)
    documents = []
    errors = []

    if not path.exists():
        errors.append(f"Path not found: {path} (load_pdfs_from_folder)")
        return documents, errors

    if path.is_dir():
        pdf_files = sorted(path.glob("*.pdf"))
    else:
        pdf_files = [path]

    if not pdf_files:
        errors.append(f"No PDF files found in: {path} (load_pdfs_from_folder)")
        return documents, errors

    for pdf_file in pdf_files:
        try:
            reader = PdfReader(pdf_file)
            file_docs = extract_pages( 
                reader = reader,
                source_name = pdf_file.name,
                candidate_id = pdf_file.stem
            )
            if not file_docs:
                errors.append(f"{pdf_file.name}): no extractable text found (load_pdfs_from_folder)")
            else:
                documents.extend(file_docs)
        except Exception as e:
            errors.append(f"{pdf_file.name}: could not be read ({e}). (load_pdfs_from_folder)")
            
    return documents, errors


# load multiple PDFs from Streamlit's st.file_uploader 
def load_uploaded_pdfs(uploaded_files): # returns (documents, errors)
    documents = []
    errors = []
    
    for uploaded_file in uploaded_files:
        file_name = uploaded_file.name
        candidate_id = Path(file_name).stem
        
        try:
            pdf_bytes = uploaded_file.getvalue()
            if not pdf_bytes:
                errors.append(f"{file_name}: uploaded file is empty (load_uploaded_pdfs)")
                continue
            
            reader = PdfReader(io.BytesIO(pdf_bytes))
            file_docs = extract_pages(
                reader=reader,
                source_name=file_name,
                candidate_id=candidate_id,
            )
            if not file_docs: 
                errors.append(f"{file_name}: no extractable text found (load_uploaded_pdfs)")
            else:
                documents.extend(file_docs)
        except Exception as e:
            errors.append(f"{file_name}: could not be read ({e}) (load_uploaded_pdfs)")

    return documents, errors


# split resume pages into overlapping chunks while preserving candidate metadata
def chunk_documents(pages, chunk_size = 150, chunk_overlap = 30): # changed chunk size from 150 to 200
    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than 0. (chunk_documents)")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("Overlap must be at least 0 and smaller than chunk size. (chunk_documents)")
    if not pages:
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", " "],
    )
    return splitter.split_documents(pages)

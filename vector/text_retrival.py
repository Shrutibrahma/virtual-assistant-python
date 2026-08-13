import os
from pinecone import Pinecone, ServerlessSpec
import pandas as pd
from PyPDF2 import PdfReader
from docx import Document
from uuid import uuid4
from typing import List, Dict, Any
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OpenAIEmbeddings
from langchain_community.vectorstores import Pinecone as LangPinecone
import asyncio
from dotenv import load_dotenv


class Retrieval:
    def __init__(self, index_name: str = "document-index", dimension: int = 1536):
        load_dotenv()
        # Initialize Pinecone
        self.pinecone_api_key = os.getenv("PINECONE_API_KEY")
        self.openai_api_key = os.getenv("OPENAI_API_KEY")

        # Raise an error if the keys are not provided
        if not self.pinecone_api_key or not self.openai_api_key:
            raise ValueError("API keys are missing! Check your environment variables.")
        self.pc = Pinecone(api_key=self.pinecone_api_key)
        self.index_name = index_name
        if index_name not in self.pc.list_indexes().names():
            self.pc.create_index(
                name=index_name,
                dimension=dimension,
                metric='cosine',
                spec=ServerlessSpec(
                    cloud='aws',
                    region='us-east-1'
                )
            )
        self.index = self.pc.Index(index_name)
        self.embeddings_model = OpenAIEmbeddings(openai_api_key=self.openai_api_key)
        self.namespace = "ai_receptionist"

    async def upload_document(self, file_path: str) -> Dict[str, Any]:
        """
        Upload a document (PDF, TXT, DOCX), extract text, create embeddings, split into chunks,
        and upload to Pinecone database.
        """
        file_name = os.path.basename(file_path)
        document_id = str(uuid4())

        # Extract text from the file
        if file_path.endswith(".pdf"):
            reader = PdfReader(file_path)
            text = "\n".join(page.extract_text() for page in reader.pages)
        elif file_path.endswith(".docx"):
            doc = Document(file_path)
            text = "\n".join(paragraph.text for paragraph in doc.paragraphs)
        elif file_path.endswith(".txt"):
            with open(file_path, 'r', encoding='utf-8') as f:
                text = f.read()
        else:
            raise ValueError("Unsupported file format")

        # Split text into chunks
        splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        chunks = splitter.split_text(text)

        # Generate embeddings and upload to Pinecone
        metadata = {"file_name": file_name, "document_id": document_id}
        vectors = []
        for i, chunk in enumerate(chunks):
            chunk_id = f"{document_id}_{i}"
            embedding = await asyncio.to_thread(self.embeddings_model.embed_query, chunk)
            vectors.append((chunk_id, embedding, {**metadata, "chunk_index": i, "text": chunk}))

        await asyncio.to_thread(self.index.upsert, vectors=vectors,  namespace=self.namespace)

        return {"file_name": file_name, "document_id": document_id, "chunk_count": len(chunks)}

    async def retrieve_relevant_text(self, question: str, top_k: int = 5, min_score: float = 0.7) -> str:
        """
        Retrieve relevant text from the Pinecone database based on the given question,
        merge all the retrieved texts into one single text, and remove duplicates.
        """
        # Generate the query embedding
        query_embedding = await asyncio.to_thread(self.embeddings_model.embed_query, question)

        # Query the Pinecone index
        results = await asyncio.to_thread(self.index.query, vector=query_embedding,namespace = self.namespace, top_k=top_k, include_metadata=True)

        # Filter matches based on similarity score and collect relevant texts
        relevant_texts = set()
        for match in results["matches"]:
            score = match.get("score", 0)
            if score is not None and score >= min_score:  # Only include high-scoring matches
                text = match["metadata"]["text"]
                if text not in relevant_texts:  # Avoid duplicates
                    relevant_texts.add(text)

        # Merge all the filtered relevant texts into a single string
        merged_text = "\n".join(list(relevant_texts))

        return merged_text.strip()

    async def delete_document_by_filename(self, file_name: str) -> Dict[str, Any]:
        """
        Delete all data in the Pinecone database associated with a given file name.
        """
        try:
            # Use a fixed dimension for the placeholder vector (Pinecone typically uses 1536 for OpenAI embeddings)
            VECTOR_DIM = 1536  # Adjust this to match your embedding dimension
            
            # Query all vectors with the specified file name
            results = await asyncio.to_thread(
                self.index.query,
                vector=[0] * VECTOR_DIM,  # Placeholder vector with correct dimension
                top_k=10000,  # Large number to get all relevant matches
                filter={"file_name": file_name},
                include_metadata=True
            )
            
            # Extract vector IDs to delete
            vector_ids_to_delete = [match["id"] for match in results.get("matches", [])]
            
            if vector_ids_to_delete:
                # Delete vectors in batches to avoid timeout issues
                BATCH_SIZE = 100
                for i in range(0, len(vector_ids_to_delete), BATCH_SIZE):
                    batch = vector_ids_to_delete[i:i + BATCH_SIZE]
                    await asyncio.to_thread(self.index.delete, ids=batch)
                
                return {
                    "status": "success",
                    "deleted_count": len(vector_ids_to_delete),
                    "message": f"Successfully deleted {len(vector_ids_to_delete)} vectors for file {file_name}"
                }
            else:
                return {
                    "status": "success",
                    "deleted_count": 0,
                    "message": f"No data found for file {file_name}"
                }
                
        except Exception as e:
            error_message = f"Error deleting document: {str(e)}"
            print(error_message)
            return {
                "status": "error",
                "message": error_message
            }

        
    async def process_excel_file(self, file_path: str, sheet_name: str = None) -> pd.DataFrame:
        try:
            # Read all sheets if sheet_name is None
            if sheet_name is None:
                all_sheets = pd.read_excel(file_path, sheet_name=None)
                # Combine all sheets with sheet name as prefix for column names
                combined_df = pd.DataFrame()
                for sheet_name, df in all_sheets.items():
                    df.columns = [f"{sheet_name}_{col}" for col in df.columns]
                    combined_df = pd.concat([combined_df, df], axis=1)
                return combined_df
            return pd.read_excel(file_path, sheet_name=sheet_name)
        except Exception as e:
            raise ValueError(f"Error processing Excel file: {e}")

    async def process_csv_file(self, file_path: str) -> pd.DataFrame:
        try:
            return pd.read_csv(file_path)
        except Exception as e:
            raise ValueError(f"Error processing CSV file: {e}")

    async def convert_dataframe_to_text(self, df: pd.DataFrame) -> List[str]:
        chunks = []
        num_rows = len(df)
        
        # Convert column names to a more readable format
        columns_text = "Columns: " + ", ".join(df.columns)
        chunks.append(columns_text)
        
        # Process rows in smaller chunks
        for i in range(0, num_rows, 5):
            chunk_df = df.iloc[i:i + 5]
            # Create a more structured text representation
            rows_text = []
            for idx, row in chunk_df.iterrows():
                row_text = f"Row {idx + 1}:\n"
                for col in df.columns:
                    row_text += f"  {col}: {row[col]}\n"
                rows_text.append(row_text)
            chunk_text = "\n".join(rows_text)
            chunks.append(chunk_text)
            
        return chunks

    async def upload_tabular_data(self, file_path: str, sheet_name: str = None) -> Dict[str, Any]:
        try:
            file_name = os.path.basename(file_path)
            document_id = str(uuid4())

            # Process file based on extension
            if file_path.endswith(('.xlsx', '.xls')):
                df = await self.process_excel_file(file_path, sheet_name)
                file_type = 'excel'
            elif file_path.endswith('.csv'):
                df = await self.process_csv_file(file_path)
                file_type = 'csv'
            else:
                raise ValueError("Unsupported file format. Please provide Excel or CSV file.")

            print(f"Processing file: {file_name}")
            print(f"Total rows: {len(df)}")

            # Convert DataFrame to text chunks with improved formatting
            chunks = await self.convert_dataframe_to_text(df)
            print(f"Created {len(chunks)} chunks")

            # Generate embeddings and upload to Pinecone with enhanced metadata
            base_metadata = {
                "file_name": file_name,
                "document_id": document_id,
                "file_type": file_type,
                "total_rows": len(df),
                "columns": ','.join(df.columns),
                "is_tabular": True
            }

            vectors = []
            for i, chunk in enumerate(chunks):
                chunk_id = f"{document_id}_{i}"
                embedding = await asyncio.to_thread(self.embeddings_model.embed_query, chunk)
                
                chunk_metadata = {
                    **base_metadata,
                    "chunk_index": i,
                    "text": chunk,
                    "row_range": f"{i*5}-{min((i+1)*5, len(df))}" if i > 0 else "header",
                    "chunk_type": "header" if i == 0 else "data"
                }
                vectors.append((chunk_id, embedding, chunk_metadata))

            print(f"Uploading {len(vectors)} vectors to Pinecone")
            await asyncio.to_thread(self.index.upsert, vectors=vectors, namespace=self.namespace)

            return {
                "file_name": file_name,
                "document_id": document_id,
                "chunk_count": len(chunks),
                "total_rows": len(df),
                "columns": list(df.columns),
                "file_type": file_type
            }
        except Exception as e:
            print(f"Error in upload_tabular_data: {str(e)}")
            raise

    async def retrieve_tabular_data(self, question: str, top_k: int = 5, min_score: float = 0.5) -> Dict[str, Any]:
        try:
            print(f"Processing query: {question}")

            # Generate query embedding asynchronously
            query_embedding = await asyncio.to_thread(self.embeddings_model.embed_query, question)
            print("Query embedding generated.")

            # Perform vector-based search asynchronously with increased top_k
            print("Querying Pinecone index...")
            vector_results = await asyncio.to_thread(
                self.index.query,
                vector=query_embedding,
                top_k=top_k,
                filter={"is_tabular": True},
                include_metadata=True,
                namespace=self.namespace
            )

            if not vector_results.get("matches"):
                print("No matches found from vector search.")
                return {"text_format": "No matching records found."}

            print(f"Vector search found {len(vector_results['matches'])} matches")

            # Extract query terms and normalize them
            query_terms = set(term.lower().strip() for term in question.split())

            # Enhanced relevance scoring
            relevant_rows = []
            for match in vector_results["matches"]:
                metadata = match["metadata"]
                text = metadata["text"]
                
                # Skip header row for actual data queries
                if metadata.get("chunk_type") == "header" and len(vector_results["matches"]) > 1:
                    continue

                # Calculate term match score
                text_lower = text.lower()
                matching_terms = sum(1 for term in query_terms if term in text_lower)
                term_score = matching_terms / len(query_terms) if query_terms else 0

                # Combine vector similarity and term matching scores
                combined_score = (match["score"] + term_score) / 2
                
                if combined_score >= min_score:
                    relevant_rows.append({
                        "text": text,
                        "row_range": metadata.get("row_range", "unknown"),
                        "file_name": metadata["file_name"],
                        "similarity_score": combined_score
                    })

            if not relevant_rows:
                print("No relevant rows after hybrid filtering.")
                return {"text_format": "No relevant records found."}

            # Sort relevant rows by combined similarity score
            relevant_rows.sort(key=lambda x: x["similarity_score"], reverse=True)

            # Return all relevant matches
            results = []
            for row in relevant_rows:
                formatted_text = f"(Rows {row['row_range']}) {row['text']}"
                formatted_text = formatted_text.replace("\n", " ")
                results.append({
                    "text": formatted_text,
                    "score": row["similarity_score"]
                })

            return { 
                "matches": results,
                "total_matches": len(results)
            }

        except Exception as e:
            print(f"Error in retrieve_tabular_data: {str(e)}")
            raise

# async def main():
#     try:
#         print("Initializing Retrieval...")
#         retrieval = Retrieval()
        
#         # Upload the file
#         # print("Uploading file...")
#         # upload_result = await retrieval.upload_tabular_data(
#         #     r"C:\Users\likhi\Downloads\Book1 1.xlsx"
#         # )
#         # print("Upload result:", upload_result)
        
#         # Retrieve data with the improved function
#         print("\nRetrieving data...")
#         response = await retrieval.retrieve_tabular_data(
#             "anusha appointment details"
#         )
        
#         # Print results in a more readable format
#         print("\nRetrieval results:")
#         if "matches" in response:
#             for idx, match in enumerate(response["matches"], 1):
#                 print(f"\nMatch {idx}:")
#                 print(f"Text: {match['text']}")
#                 print(f"Score: {match['score']:.3f}")
#         else:
#             print("No matches found")
        
#     except Exception as e:
#         print(f"Error in main: {str(e)}")

# asyncio.run(main())
from fastapi import FastAPI, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import logging
import httpx
import asyncio
from vector.text_retrival import Retrieval
from chat.chat_retrival import ChatHistory
from typing import Dict
from contextlib import asynccontextmanager
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from fastapi.responses import FileResponse
import os
from dotenv import load_dotenv
from pinecone.grpc import PineconeGRPC as Pinecone

pc = Pinecone(api_key="pcsk_fETXM_JFb3FhWfDjtWESdthBDWmo2kgGXcrW8cFy51hMm1TwxDH3DwaifUwuWL8Ago5nQ")
load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        app.state.http_client = httpx.AsyncClient()
        app.state.thread_pool = ThreadPoolExecutor(max_workers=10)
        yield
    except asyncio.CancelledError:
        pass
    finally:
        await app.state.http_client.aclose()
        app.state.thread_pool.shutdown()

app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ConnectionPool:
    def __init__(self, pool_size: int = 10):
        self.chat_pool = [ChatHistory() for _ in range(pool_size)]
        self.retrieval_pool = [Retrieval() for _ in range(pool_size)]
        self._pool_size = pool_size
        self._chat_index = 0
        self._retrieval_index = 0
        self._lock = asyncio.Lock()

    async def get_chat(self):
        async with self._lock:
            chat = self.chat_pool[self._chat_index]
            self._chat_index = (self._chat_index + 1) % self._pool_size
            return chat

    async def get_retrieval(self):
        async with self._lock:
            retrieval = self.retrieval_pool[self._retrieval_index]
            self._retrieval_index = (self._retrieval_index + 1) % self._pool_size
            return retrieval

pool = ConnectionPool()

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class QASystem:
    def __init__(self):
        self.OPENAI_API_KEY = OPENAI_API_KEY

    async def generate_answer(self, prompt: str, http_client: httpx.AsyncClient) -> Dict:
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.OPENAI_API_KEY}"
        }

        payload = {
            "model": "gpt-4o",
            "messages": [
                {"role": "user", "content": prompt}
            ],
            "max_tokens": 300
        }

        try:
            # Introduce a delay to prevent too many requests at once
            await asyncio.sleep(0.5)
            
            response = await http_client.post(
                "https://api.openai.com/v1/chat/completions",
                headers=headers,
                json=payload,
                timeout=30.0
            )

            response.raise_for_status()
            response_json = response.json()
            model_response = response_json['choices'][0]['message']['content']
            return {"response": model_response}

        except Exception as e:
            logger.error(f"Error in generate_answer: {str(e)}")
            return {"error": str(e)}

qa_system = QASystem()

@app.get("/")
async def read_root():
    return {"message": "Welcome to the FastAPI application!"}
@app.get("/favicon.ico")
async def favicon():
    return FileResponse(r"C:\Users\likhi\OneDrive\Documents\jpmc\download.png")
@app.post("/ask_jpmc")
async def ask_receptionist(question: str = Form(...), user_id: str = Form(...)):
    chat = await pool.get_chat()
    retrieval = await pool.get_retrieval()
    id = user_id
    logger.info(f"session id: {id}")
    
    relevant_history = await chat.get_last_n_chats(id)
    relevant_history = relevant_history or "No chat history available."

    # Separate query prompts for document and tabular data
    doc_query_prompt = f"""Given the user's question: '{question}' and the chat history: '{relevant_history}', 
    create a precise query to search text documents about Purview services locations, interviews, and programs.
    Return only the generated query string, without any explanation."""

    tabular_query_prompt = f"""Given the user's question: '{question}' and the chat history: '{relevant_history}', 
    create a precise query to search tabular data about appointments, leaves, and personal information.
    Focus on extracting specific identifiers, dates, or names that would appear in structured data.
    Return only the generated query string, without any explanation. remember the tabular data is stored in vector data base so no sql queries or anything just a simple query to get the data."""

    db_type_prompt = f"""
    You are a professional receptionist at Purview Services,Analyze this question and respond with exactly one word - either 'document' or 'none' or 'excel' or 'both':
    Question: {question}

    Rules:
    - Answer 'document' if the question needs information from text documents the documents contain all the information about Purview Services what and where everything is happening it contains the location of places, interviews, induction programes and anything will be in documention.
    - Answer 'excel' if the question needs information from tabular documents like exceel or csv all the details regarding the appointments, leaves personal information will eb in excel or csv files.
    - Answer 'none' if it's a general question that doesn't need additional data.
    - Answer 'both' iif the question needs information from tabular documents and text documents.
    additional details:
    Chat history: {relevant_history}

    Respond with just one word: document or none or excel or both.
    
    - look into chat history too to get an idea on what the user is asking for.
    """
    
    try:
        # Get database type
        db_type_response = await qa_system.generate_answer(db_type_prompt, app.state.http_client)
        if "error" in db_type_response:
            raise Exception(f"Error determining database type: {db_type_response['error']}")

        db_type = db_type_response["response"].strip().lower()
        db_type = ''.join(c for c in db_type if c.isalpha())
        logger.info(f"Database type determined: {db_type}")

        # Initialize context_text
        context_text = ""
        
        # Handle different database types with specific queries
        if db_type == "document":
            doc_query = (await qa_system.generate_answer(doc_query_prompt, app.state.http_client))["response"].strip()
            context_text = await retrieval.retrieve_relevant_text(doc_query)
            logger.info(f"Document query: {doc_query}")
            logger.info(f"Context text(document): {context_text}")

        elif db_type == "excel":
            tab_query = (await qa_system.generate_answer(tabular_query_prompt, app.state.http_client))["response"].strip()
            context_text = await retrieval.retrieve_tabular_data(tab_query)
            logger.info(f"Tabular query: {tab_query}")
            logger.info(f"Context text(excel): {context_text}")

        elif db_type == "both":
            doc_query = (await qa_system.generate_answer(doc_query_prompt, app.state.http_client))["response"].strip()
            tab_query = (await qa_system.generate_answer(tabular_query_prompt, app.state.http_client))["response"].strip()
            
            # Retrieve both types of data with their specialized queries
            doc_context = await retrieval.retrieve_relevant_text(doc_query)
            tab_context = await retrieval.retrieve_tabular_data(tab_query)
            context_text = f"Document Information:\n{doc_context}\n\nTabular Information:\n{tab_context}"
            
            logger.info(f"Document query: {doc_query}")
            logger.info(f"Tabular query: {tab_query}")
            logger.info(f"Combined context: {context_text}")
        

        # Step 4: Build the final prompt
        full_prompt = f"""
        Context Information:
        {context_text if db_type == 'document' or 'excel' or 'both' else 'No relevant context available.'}

        Recent Chat History:
        {relevant_history}

        Current Question:
        {question}

        You are a professional receptionist at Purview Services and your name is "MAYA", responding politely and clearly like a human. Reference conversation history for consistency and keep answers concise and professional.

        Guidelines:
        Connecting Calls: Only connect calls to human assistance. If asked to connect to someone else, respond: "I can’t connect you to [Person X]. If you’d like, I can connect you to human assistance." If the user agrees, confirm: "Connecting you to human assistance. 11122002"

        Appointments: Verify appointment details (name, time, person they’re meeting) from the context information.

        If the details match: "Your appointment is confirmed. do you want me to connect with human assitance for further assistance?"
        If no match: "I couldn’t find your appointment. Let me connect you to human assistance for further assistance."
        Normal Conversations: Respond naturally, without robotic phrases or unnecessary prefaces. Always maintain a friendly and professional tone.

        Sensitive Information: Verify identities before sharing confidential details. Ensure security and discretion in all interactions
        """
        # Step 5: Generate the final response
        logger.info(f"full prompt: {full_prompt}")
        response_data = await qa_system.generate_answer(full_prompt, app.state.http_client)
        logger.info(f"answer: {response_data}")
        if "error" in response_data:
            raise Exception(f"Error generating final response: {response_data['error']}")

        cleaned_response = response_data["response"].replace('\n', ' ').replace('*', '').strip()
        cleaned_response = cleaned_response.replace("A:", ' ')
        await chat.save_chat(id,question,cleaned_response)

        return JSONResponse(
            content={"answer": cleaned_response, "status": "success"},
            status_code=200
        )

    except Exception as e:
        logger.error(f"Error processing question: {str(e)}")
        return JSONResponse(
            content={
                "answer": "I apologize, but I'm experiencing technical difficulties. Please try your question again.",
                "status": "error",
                "details": str(e)
            },
            status_code=500
        )


@app.post("/upload")
async def upload_file(file: UploadFile) -> JSONResponse:
    try:
        # Get retrieval object from pool
        retrieval = await pool.get_retrieval()
        if retrieval is None:
            raise Exception("Failed to get retrieval object from pool")

        # Create upload directory if it doesn't exist
        upload_path = f"uploaded_files/{file.filename}"
        os.makedirs("uploaded_files", exist_ok=True)

        # Save uploaded file
        with open(upload_path, "wb") as buffer:
            buffer.write(await file.read())

        file_extension = os.path.splitext(file.filename)[-1].lower()
        
        # Define handlers with proper async execution
        async def handle_document():
            return await retrieval.upload_document(upload_path)

        async def handle_tabular():
            return await retrieval.upload_tabular_data(upload_path)

        # Map file extensions to appropriate handlers
        handlers = {
            ".txt": handle_document,
            ".pdf": handle_document,
            ".docx": handle_document,
            ".csv": handle_tabular,
            ".xlsx": handle_tabular,
            ".xls": handle_tabular
        }

        if file_extension not in handlers:
            raise ValueError(f"Unsupported file extension: {file_extension}")

        # Execute the appropriate handler
        result = await handlers[file_extension]()

        # Clean up the uploaded file after processing
        try:
            os.remove(upload_path)
        except Exception as e:
            logger.warning(f"Failed to clean up uploaded file {upload_path}: {str(e)}")

        logger.info(f"File {file.filename} processed successfully")
        return JSONResponse(
            content={
                "status": "success",
                "message": "File uploaded and processed successfully",
                "data": result
            },
            status_code=200
        )

    except ValueError as ve:
        logger.error(f"Validation error for file {file.filename}: {str(ve)}")
        return JSONResponse(
            content={
                "status": "error",
                "message": str(ve),
                "error_type": "validation_error"
            },
            status_code=400
        )
    except Exception as e:
        logger.error(f"Error processing file {file.filename}: {str(e)}")
        return JSONResponse(
            content={
                "status": "error",
                "message": "Failed to process file",
                "details": str(e),
                "error_type": "processing_error"
            },
            status_code=500
        )
    finally:
        # Ensure the uploaded file is cleaned up in case of errors
        if 'upload_path' in locals():
            try:
                if os.path.exists(upload_path):
                    os.remove(upload_path)
            except Exception as e:
                logger.warning(f"Failed to clean up uploaded file in finally block: {str(e)}")

@app.post("/get_chat_history")
async def get_history(session_id: str = Form(...)):
    """
    Endpoint to retrieve chat history for a given session.
    
    Args:
        session_id (str): Session ID from form data
        
    Returns:
        dict: Response containing success status, message, and chat data
    """
    try:
        if not session_id or not session_id.strip():
            return JSONResponse(
                status_code=400,
                content={
                    "success": False,
                    "message": "Session ID is required",
                    "data": []
                }
            )
            
        chat = await pool.get_chat()
        result = await chat.get_all_chats_json(session_id)
        
        return JSONResponse(
            status_code=200 if result["success"] else 404,
            content=result
        )
        
    except ValueError as ve:
        return JSONResponse(
            status_code=400,
            content={
                "success": False,
                "message": str(ve),
                "data": []
            }
        )
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "message": f"Server error: {str(e)}",
                "data": []
            }
        )
    
@app.delete("/clear_chat_history")
async def clear_history(user_id: str = Form(...)):
    chat = await pool.get_chat()
    await chat.clear_history(user_id)
    return {"message": "Chat history cleared successfully."}
@app.delete("/clear_file_data")
async def clear_history(file_name: str = Form(...)):
    try:
        retrieval = await pool.get_retrieval()
        result = await retrieval.delete_document_by_filename(file_name)
        
        if result["status"] == "error":
            raise HTTPException(status_code=500, detail=result["message"])
            
        return {
            "status": "success",
            "message": result["message"],
            "deleted_count": result.get("deleted_count", 0)
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
@app.delete("/clear_all_data")
async def clear_all_data():
    try:
        index = pc.Index(host="https://document-index-twti5pf.svc.aped-4627-b74a.pinecone.io")

        result = index.delete(delete_all=True, namespace="ai_receptionist")
        
        if result["status"] == "error":
            raise HTTPException(status_code=500, detail=result["message"])
            
        return {
            "status": "success",
            "message": result["message"],
            "deleted_count": result.get("deleted_count", 0)
        }
        
    except Exception as e:
        import traceback
        error_trace = traceback.format_exc()
        print(f"Error in delete_all_documents: {str(e)}\n{error_trace}")
        return {"status": "error", "message": f"Deletion failed: {str(e)}"}

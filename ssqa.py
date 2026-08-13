from fastapi import FastAPI, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import logging
import httpx
import asyncio
from contextlib import asynccontextmanager
from concurrent.futures import ThreadPoolExecutor
import os
from dotenv import load_dotenv
import pandas as pd
from typing import Dict

# Load environment variables
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# FastAPI lifespan to manage resources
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

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Logging configuration
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Class to handle OpenAI API interactions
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
            await asyncio.sleep(0.5)  # Rate limiting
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

# Global variable to store the CSV data
csv_data = None
csv_file_path = "uploaded_files/data.csv"

@app.get("/")
async def read_root():
    return {"message": "Welcome to the CSV Query API!"}

@app.post("/upload")
async def upload_file(file: UploadFile) -> JSONResponse:
    global csv_data
    try:
        # Validate file extension
        if not file.filename.lower().endswith('.csv'):
            raise ValueError("Only CSV files are supported")

        # Create upload directory
        os.makedirs("uploaded_files", exist_ok=True)

        # Save uploaded file
        upload_path = csv_file_path
        with open(upload_path, "wb") as buffer:
            buffer.write(await file.read())

        # Load CSV into pandas
        csv_data = pd.read_csv(upload_path)
        logger.info(f"CSV file {file.filename} uploaded and loaded successfully")

        return JSONResponse(
            content={
                "status": "success",
                "message": "CSV file uploaded and processed successfully",
                "columns": csv_data.columns.tolist()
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

@app.post("/ask")
async def ask_question(question: str = Form(...)):
    global csv_data
    try:
        if csv_data is None:
            raise HTTPException(status_code=400, detail="No CSV file uploaded")

        # Step 1: Generate prompt to identify relevant columns
        column_prompt = f"""
        Given the user's question: '{question}',
        analyze the question and identify the relevant columns from the following CSV columns: {csv_data.columns.tolist()}.
        Return only a comma-separated list of relevant column names, without any explanation.
        """
        column_response = await qa_system.generate_answer(column_prompt, app.state.http_client)
        if "error" in column_response:
            raise Exception(f"Error identifying columns: {column_response['error']}")

        relevant_columns = column_response["response"].strip().split(",")
        relevant_columns = [col.strip() for col in relevant_columns if col.strip() in csv_data.columns]
        logger.info(f"Relevant columns: {relevant_columns}")

        # Step 2: Generate query to fetch relevant data
        query_prompt = f"""
        Given the user's question: '{question}' and the relevant CSV columns: {relevant_columns},
        create a precise query to search the CSV data. The query should be a simple string that can be used with pandas to filter rows (e.g., "column_name == 'value'").
        Return only the query string, without any explanation. If no specific filter can be determined, return an empty string.
        """
        query_response = await qa_system.generate_answer(query_prompt, app.state.http_client)
        if "error" in query_response:
            raise Exception(f"Error generating query: {query_response['error']}")

        query = query_response["response"].strip()
        logger.info(f"Generated query: {query}")

        # Step 3: Fetch relevant data from CSV
        if query:
            try:
                filtered_data = csv_data.query(query)[relevant_columns]
            except Exception as e:
                logger.warning(f"Query execution failed: {str(e)}, returning all relevant columns")
                filtered_data = csv_data[relevant_columns]
        else:
            filtered_data = csv_data[relevant_columns]

        # Convert data to string for context
        context_text = filtered_data.to_string(index=False)
        logger.info(f"Retrieved data:\n{context_text}")

        # Step 4: Generate final answer
        final_prompt = f"""
        Context Information from CSV:
        {context_text}

        Current Question:
        {question}

        You are an assistant that provides concise and accurate answers based on the provided CSV data.
        Respond clearly and professionally, using only the relevant information from the context.
        If the data doesn't contain enough information to answer, say so politely.
        """
        response_data = await qa_system.generate_answer(final_prompt, app.state.http_client)
        if "error" in response_data:
            raise Exception(f"Error generating final response: {response_data['error']}")

        cleaned_response = response_data["response"].replace('\n', ' ').replace('*', '').strip()
        logger.info(f"Final answer: {cleaned_response}")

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

@app.delete("/clear_csv")
async def clear_csv():
    global csv_data
    try:
        if os.path.exists(csv_file_path):
            os.remove(csv_file_path)
            csv_data = None
            logger.info("CSV file deleted successfully")
            return {
                "status": "success",
                "message": "CSV file cleared successfully"
            }
        else:
            return {
                "status": "success",
                "message": "No CSV file to clear"
            }
    except Exception as e:
        logger.error(f"Error clearing CSV: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))
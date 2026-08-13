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
import re 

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
            "max_tokens": 500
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

# Global variable to store the CSV data and date column
csv_data = None
csv_file_path = "uploaded_files/data.csv"
date_column = None

@app.get("/")
async def read_root():
    return {"message": "Welcome to the Energy Explanation Tool!"}

@app.post("/upload")
async def upload_file(file: UploadFile) -> JSONResponse:
    global csv_data, date_column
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
        
        # Detect potential date columns
        date_column = None
        for col in csv_data.columns:
            try:
                pd.to_datetime(csv_data[col], errors='coerce')
                date_column = col
                csv_data[col] = pd.to_datetime(csv_data[col], errors='coerce')
                break
            except:
                try:
                    # Check if column contains years (e.g., 2020)
                    if csv_data[col].astype(str).str.match(r'^\d{4}$').any():
                        date_column = col
                        break
                except:
                    continue
        
        # Log sample data for debugging
        logger.info(f"CSV file {file.filename} uploaded and loaded successfully. Date column: {date_column}")
        logger.info(f"Sample data:\n{csv_data.head(5).to_string(index=False)}")

        return JSONResponse(
            content={
                "status": "success",
                "message": "CSV file uploaded and processed successfully",
                "columns": csv_data.columns.tolist(),
                "date_column": date_column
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

@app.post("/insights")
async def generate_insights():
    global csv_data
    try:
        if csv_data is None:
            raise HTTPException(status_code=400, detail="No CSV file uploaded. Please upload a CSV file first.")

        # Step 1: Summarize the data
        summary_prompt = f"""
        You are an energy data analyst. Given the following CSV columns: {csv_data.columns.tolist()},
        and a sample of the data:
        {csv_data.head(10).to_string(index=False)},
        
        Provide a brief summary of the dataset, focusing on energy-related metrics (e.g., consumption, production, efficiency).
        Identify key columns and describe the type of energy data (e.g., electricity, gas, renewable).
        Return a concise summary in 2-3 sentences.
        """
        summary_response = await qa_system.generate_answer(summary_prompt, app.state.http_client)
        if "error" in summary_response:
            raise Exception(f"Error generating summary: {summary_response['error']}")

        # Step 2: Generate top 10 insights
        insights_prompt = f"""
        You are an energy data analyst. Given the CSV columns: {csv_data.columns.tolist()},
        and a sample of the data:
        {csv_data.head(100).to_string(index=False)},
        
        Analyze the data to identify the top 10 most important insights related to energy.
        Insights should focus on trends, anomalies, correlations, peaks, or inefficiencies in energy metrics
        (e.g., consumption patterns, renewable energy usage, cost efficiency).
        Each insight should be concise (1-2 sentences) and actionable.
        Return the insights as a numbered list (1. to 10.).
        If the data is insufficient, provide as many insights as possible and note limitations.
        """
        insights_response = await qa_system.generate_answer(insights_prompt, app.state.http_client)
        if "error" in insights_response:
            raise Exception(f"Error generating insights: {insights_response['error']}")

        cleaned_insights = insights_response["response"].strip()
        logger.info(f"Generated insights:\n{cleaned_insights}")

        return JSONResponse(
            content={
                "status": "success",
                "summary": summary_response["response"].strip(),
                "insights": cleaned_insights
            },
            status_code=200
        )

    except Exception as e:
        logger.error(f"Error generating insights: {str(e)}")
        return JSONResponse(
            content={
                "status": "error",
                "message": "Failed to generate insights",
                "details": str(e)
            },
            status_code=500
        )
@app.post("/ask")
async def ask_question(question: str = Form(...)):
    global csv_data, date_column
    try:
        if csv_data is None:
            raise HTTPException(status_code=400, detail="No CSV file uploaded. Please upload a CSV file first.")

        # Step 1: Identify relevant columns
        column_prompt = f"""
        You are an energy data analyst. Given the user's question about energy data: '{question}',
        and the CSV columns: {csv_data.columns.tolist()},
        identify all relevant columns for answering the question.
        - For 'total energy' or 'highest energy', include all numeric energy columns (e.g., Hydroelectric Power, Solar Energy, Wind Energy, Biomass Energy, Biodiesel), excluding Year, Month, Sector.
        - For specific energy sources (e.g., 'solar energy'), include only the relevant column (e.g., Solar Energy) and Year.
        - For sector-specific queries (e.g., 'Industrial sector'), include Sector and all energy columns.
        - For comparisons (e.g., 'Solar vs. Wind'), include the specified energy columns and Year.
        - For monthly trends, include Month and energy columns.
        - Always include Year for time-based questions (specific year or 'any year').
        Return only a comma-separated list of relevant column names.
        Examples:
        - 'total energy in 2020': 'Year,Hydroelectric Power,Geothermal Energy,Solar Energy,...'
        - 'solar energy growth': 'Year,Solar Energy'
        - 'energy by Industrial sector': 'Year,Sector,Hydroelectric Power,Solar Energy,...'
        - 'Solar vs. Wind': 'Year,Solar Energy,Wind Energy'
        - 'monthly energy in 2021': 'Year,Month,Hydroelectric Power,Solar Energy,...'
        """
        column_response = await qa_system.generate_answer(column_prompt, app.state.http_client)
        if "error" in column_response:
            raise Exception(f"Error identifying columns: {column_response['error']}")

        relevant_columns = column_response["response"].strip().split(",")
        relevant_columns = [col.strip() for col in relevant_columns if col.strip() in csv_data.columns]
        logger.info(f"Relevant columns: {relevant_columns}")

        # Step 2: Generate query and aggregation
        query_prompt = f"""
        You are an energy data analyst. Given the user's question: '{question}',
        the relevant CSV columns: {relevant_columns},
        and a date column: '{date_column}',
        create a query to process the data. The query should include:
        - A Pandas filter query (e.g., "Year == 2020" or "Sector == 'Industrial'"). Use an empty string if no filter applies.
        - An aggregation operation (e.g., "sum(Solar Energy)") or list of operations.
        - A group_by column (e.g., "Year", "Month", or empty string).
        - For 'total energy', sum all energy columns.
        - For 'highest energy', group by Year, sum energy columns, find max.
        - For 'source' questions, sum each energy column, find max.
        - For sector queries, filter by Sector and sum energy columns.
        - For monthly trends, group by Month and sum energy columns.
        - For growth rates, sum by Year and compute (sum(year+1) - sum(year)) / sum(year).
        - For comparisons, sum specified columns by Year.
        - Detect years (e.g., '2020') or use 'any year' for max/min.
        Return a JSON object:
        {{
            "filter_query": "<filter query string>",
            "aggregation": "<aggregation operation or list>",
            "group_by": "<column or empty string>"
        }}
        Examples:
        - 'total energy in 2020':
        {{
            "filter_query": "Year == 2020",
            "aggregation": ["sum(Hydroelectric Power)", "sum(Solar Energy)", ...],
            "group_by": ""
        }}
        - 'highest energy in any year':
        {{
            "filter_query": "",
            "aggregation": ["sum(Hydroelectric Power)", "sum(Solar Energy)", ...],
            "group_by": "Year"
        }}
        - 'energy by Industrial sector in 2021':
        {{
            "filter_query": "Year == 2021 & Sector == 'Industrial'",
            "aggregation": ["sum(Hydroelectric Power)", "sum(Solar Energy)", ...],
            "group_by": ""
        }}
        - 'solar energy growth':
        {{
            "filter_query": "",
            "aggregation": ["sum(Solar Energy)"],
            "group_by": "Year"
        }}
        - 'monthly energy in 2021':
        {{
            "filter_query": "Year == 2021",
            "aggregation": ["sum(Hydroelectric Power)", "sum(Solar Energy)", ...],
            "group_by": "Month"
        }}
        """
        query_response = await qa_system.generate_answer(query_prompt, app.state.http_client)
        if "error" in query_response:
            raise Exception(f"Error generating query: {query_response['error']}")

        try:
            query_data = eval(query_response["response"].strip())
            filter_query = query_data.get("filter_query", "")
            aggregation = query_data.get("aggregation", "")
            group_by = query_data.get("group_by", "")
        except:
            logger.warning("Failed to parse query response, using fallback")
            filter_query = ""
            aggregation = ""
            group_by = ""

        # Fallback logic
        year_match = re.search(r'\b(20\d{2})\b', question)
        sector_match = re.search(r'\b(Commercial|Electric Power|Industrial|Residential|Transportation)\b', question, re.IGNORECASE)
        if year_match:
            filter_query = f"{date_column} == {year_match.group(1)}"
        if sector_match:
            filter_query = f"{filter_query + ' & ' if filter_query else ''}Sector == '{sector_match.group(1)}'"
        if "highest" in question.lower() and not year_match:
            group_by = date_column
            aggregation = [f"sum({col})" for col in relevant_columns if col != date_column]
        if "source" in question.lower():
            aggregation = [f"sum({col})" for col in relevant_columns if col != date_column]
        if "monthly" in question.lower():
            group_by = "Month"
            aggregation = [f"sum({col})" for col in relevant_columns if col not in [date_column, "Sector"]]
        if "growth" in question.lower():
            group_by = date_column
            aggregation = [f"sum({col})" for col in relevant_columns if col != date_column]

        logger.info(f"Generated query: {filter_query}, Aggregation: {aggregation}, Group by: {group_by}")

        # Step 3: Fetch and process data
        filtered_data = csv_data
        energy_columns = [col for col in csv_data.columns if col not in ['Year', 'Month', 'Sector'] and pd.api.types.is_numeric_dtype(csv_data[col])]
        if filter_query:
            try:
                if year_match or sector_match:
                    query_parts = []
                    if year_match:
                        year = int(year_match.group(1))
                        query_parts.append(f"({date_column}.astype(str).str.contains('{year}') | {date_column} == {year})")
                    if sector_match:
                        query_parts.append(f"Sector == '{sector_match.group(1)}'")
                    filtered_data = csv_data.query(" & ".join(query_parts))
                else:
                    filtered_data = csv_data.query(filter_query)
                logger.info(f"Filtered data:\n{filtered_data.head().to_string(index=False)}")
            except Exception as e:
                logger.warning(f"Query execution failed: {str(e)}, using all data")

        if filtered_data.empty:
            context_text = f"No data found for the specified criteria. Please check if the dataset contains records for {year_match.group(1) if year_match else 'the requested year'} and sector."
        elif "total energy" in question.lower():
            total_energy = filtered_data[energy_columns].sum().sum()
            breakdown = filtered_data[energy_columns].sum().to_dict()
            context_text = f"Total energy: {total_energy:.2f} million BTUs\nBreakdown:\n" + "\n".join([f"{col}: {val:.2f}" for col, val in breakdown.items()])
        elif "highest" in question.lower() and group_by:
            grouped_data = csv_data.groupby(group_by)[energy_columns].sum()
            total_by_group = grouped_data.sum(axis=1)
            max_group = total_by_group.idxmax()
            max_energy = total_by_group.max()
            breakdown = grouped_data.loc[max_group].to_dict()
            context_text = f"Highest energy in {max_group}: {max_energy:.2f} million BTUs\nBreakdown:\n" + "\n".join([f"{col}: {val:.2f}" for col, val in breakdown.items()])
        elif "source" in question.lower():
            sums = filtered_data[energy_columns].sum()
            max_source = sums.idxmax()
            max_value = sums.max()
            context_text = f"Highest contributing source: {max_source} with {max_value:.2f} million BTUs\nBreakdown:\n" + sums.to_string()
        elif "monthly" in question.lower():
            grouped_data = filtered_data.groupby("Month")[energy_columns].sum()
            total_by_month = grouped_data.sum(axis=1)
            context_text = f"Monthly energy trends:\n" + total_by_month.to_string()
        elif "growth" in question.lower():
            grouped_data = csv_data.groupby(date_column)[relevant_columns].sum()
            growth_rates = grouped_data.pct_change().fillna(0)
            context_text = f"Growth rates by year:\n" + growth_rates.to_string()
        elif "compare" in question.lower():
            grouped_data = filtered_data.groupby(date_column)[relevant_columns].sum()
            context_text = f"Comparison of energy sources:\n" + grouped_data.to_string()
        else:
            context_text = filtered_data[relevant_columns].to_string(index=False)

        logger.info(f"Retrieved data:\n{context_text}")

        # Step 4: Generate final answer
        final_prompt = f"""
        You are an energy data analyst. Given the following energy-related CSV data:
        {context_text}

        User's Question:
        {question}

        Provide a concise, accurate answer based on the provided data in million BTUs.
        - For 'total energy', report the sum with a breakdown.
        - For 'highest energy', specify the year or group and total with a breakdown.
        - For 'source', identify the top source and its contribution.
        - For 'monthly trends', describe the pattern (e.g., peak month).
        - For 'growth', report the percentage change by year.
        - For 'compare', summarize the contributions of specified sources.
        - If data is insufficient, suggest additional data needs.
        Return a clear, human-readable response without code.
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
                "answer": f"I apologize, but I couldn't process your question: {str(e)}. Please check if the CSV contains relevant data or try rephrasing your question.",
                "status": "error",
                "details": str(e)
            },
            status_code=500
        )
@app.delete("/clear_csv")
async def clear_csv():
    global csv_data, date_column
    try:
        if os.path.exists(csv_file_path):
            os.remove(csv_file_path)
            csv_data = None
            date_column = None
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
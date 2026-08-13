import re
from typing import List, Dict, Any
import asyncio
import aiosqlite
from concurrent.futures import ThreadPoolExecutor

class ChatHistory:
    def __init__(self, db_path: str = "chat_history.db"):
        self.db_path = db_path
        self._lock = asyncio.Lock()
        
    async def _init_db(self):
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("""
                CREATE TABLE IF NOT EXISTS chat_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    question TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            """)
            # Check if session_id exists and add if missing
            try:
                await db.execute("SELECT session_id FROM chat_history LIMIT 1")
            except Exception:
                await db.execute("ALTER TABLE chat_history ADD COLUMN session_id TEXT NOT NULL DEFAULT ''")
            await db.commit()


    async def save_chat(self, session_id: str, question: str, answer: str):
        """Save a chat interaction to the database for a specific session."""
        await self._init_db()
        async with aiosqlite.connect(self.db_path) as db:
            async with self._lock:
                await db.execute(
                    "INSERT INTO chat_history (session_id, question, answer) VALUES (?, ?, ?)",
                    (session_id, question, answer)
                )
                await db.commit()

    async def get_last_n_chats(self, session_id: str, n: int = 3) -> str:
        """Retrieve the last n chat interactions for a specific session."""
        await self._init_db()
        async with aiosqlite.connect(self.db_path) as db:
            async with db.execute(
                "SELECT question, answer FROM chat_history WHERE session_id = ? ORDER BY id DESC LIMIT ?",
                (session_id, n)
            ) as cursor:
                rows = await cursor.fetchall()
                if not rows:
                    return "No chat is present."
                # Reverse rows to maintain chronological order
                rows = reversed(rows)
                return "\n\n".join(
                    f"Q: {question}\nA: {answer}" for question, answer in rows
                )
    

    async def clear_history(self, session_id: str):
        """Clear all chat history for a specific session."""
        await self._init_db()
        async with aiosqlite.connect(self.db_path) as db:
            async with self._lock:
                await db.execute("DELETE FROM chat_history WHERE session_id = ?", (session_id,))
                await db.commit()



    async def get_all_chats_json(self, session_id: str) -> dict:
        """
        Retrieve all chats for a session with error handling.
        
        Args:
            session_id (str): The session ID to retrieve chats for
            
        Returns:
            dict: Dictionary containing success status, message, and chat data
            
        Raises:
            ValueError: If session_id is empty or invalid
            Exception: For database errors
        """
        if not session_id or not session_id.strip():
            raise ValueError("Session ID cannot be empty")
            
        try:
            async with aiosqlite.connect(self.db_path) as db:
                async with db.execute(
                    "SELECT question, answer FROM chat_history WHERE session_id = ? ORDER BY id ASC",
                    (session_id,)
                ) as cursor:
                    rows = await cursor.fetchall()
                    
                    if not rows:
                        return {
                            "success": False,
                            "message": "No chat history found for this session",
                            "data": []
                        }
                    
                    chats = [
                        {
                            "question": question,
                            "answer": answer
                        }
                        for question, answer in rows
                    ]
                    
                    return {
                        "success": True,
                        "message": "Chat history retrieved successfully",
                        "data": chats
                    }
                    
        except Exception as e:
            raise Exception(f"Database error: {str(e)}")

# Example usage
# async def main():
#     # Initialize chat history
#     chat_history = ChatHistory("example.db")
#     session_id = "session123"
    
#     # Save some sample chats
#     await chat_history.save_chat(
#         session_id,
#         "What's the weather like?",
#         "It's sunny today!"
#     )
#     await chat_history.save_chat(
#         session_id,
#         "What's the time?",
#         "It's 3:00 PM"
#     )
    
#     # Retrieve last 2 chats for the session
#     history = await chat_history.get_last_n_chats(session_id, 2)
#     print("Last 2 chats:")
#     print(history)
    
#     # Clear history for the session
#     await chat_history.clear_history(session_id)
    
#     # Verify history is cleared
#     empty_history = await chat_history.get_last_n_chats(session_id, 2)
#     print("\nAfter clearing:")
#     print(empty_history)

# if __name__ == "__main__":
#     asyncio.run(main())

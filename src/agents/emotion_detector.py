import os

from dotenv import load_dotenv
from openai import OpenAI

from src.utils.image_handler import pil_image_to_base64

load_dotenv()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
if not OPENROUTER_API_KEY:
    raise ValueError("OPENROUTER_API_KEY not found in environment variables.")

openai_client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=OPENROUTER_API_KEY)

def detect_emotion(user_input_text: str, user_image=None) -> str:
    """
    Agent for detecting user emotion.
    Analyzes text and (optionally) an image.
    Returns a string describing the emotion.
    """
    messages = [
        {"role": "system", "content": "You are an expert at detecting human emotions from text and images. Analyze the provided text and image (if available) and respond with a concise description of the user's primary emotion (e.g., anxious, concerned, worried, hopeful, curious, sad, frustrated, scared). Only respond with the emotion."}
    ]

    content_parts = [{"type": "text", "text": f"Analyze the following text for emotion: '{user_input_text}'"}]
    if user_image:
        img_str = pil_image_to_base64(user_image, format="JPEG")
        content_parts.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{img_str}"}
        })

    messages.append({"role": "user", "content": content_parts})

    try:
        completion = openai_client.chat.completions.create(
            model="openai/gpt-4o-mini-2024-07-18",
            messages=messages,
            temperature=0.1,
            max_tokens=20
        )
        emotion = completion.choices[0].message.content.strip().lower()
        return emotion
    except Exception as e:
        print(f"Error during emotion recognition: {e}")
        return "neutral"

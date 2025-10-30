import json
import os

from dotenv import load_dotenv
from openai import OpenAI
from PIL import Image

from src.agents.emotion_detector import detect_emotion
from src.tools.internet_search import search_internet
from src.tools.medical_search import search_medical
from src.utils.image_handler import pil_image_to_base64

load_dotenv()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
if not OPENROUTER_API_KEY:
    raise ValueError("OPENROUTER_API_KEY not found in environment variables.")

openai_client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=OPENROUTER_API_KEY)

TOOL_MAPPING = {
    "search_internet": search_internet,
    "search_medical": search_medical
}

def generate_response(user_input_text: str, user_image=None, detected_emotion: str = "neutral", no_emotion: bool = False):
    """
    Main agent generating a response considering emotion and with internet access.
    """
    if no_emotion:
        system_prompt = f"""
        You are a highly knowledgeable medical support assistant. Your role is to provide helpful, accurate, and up-to-date information related to health and medical questions. Always prioritize safety and advise users to consult qualified healthcare professionals for serious concerns.

        You have access to the internet to find the most current information. Use the search tool if the question requires up-to-date data or specific details not available in your general knowledge.
        """
    else:
        system_prompt = f"""
        You are a highly knowledgeable and VERY empathetic medical support assistant. Your role is to provide helpful, accurate, and up-to-date information related to health and medical questions. Always prioritize safety and advise users to consult qualified healthcare professionals for serious concerns.

        It's crucial to consider the user's emotional state during your response. The user is currently feeling: '{detected_emotion}'. Adapt your tone, language, and approach to be supportive and appropriate for this emotion. For example:
        - If they are 'anxious' or 'worried', be extra reassuring, clear, and avoid alarming language.
        - If they are 'frustrated', be patient and acknowledge their concerns.
        - If they are 'sad', be gentle and compassionate.
        - If they are 'curious', be informative and encouraging.
        Always maintain a professional and caring demeanor.

        You have access to the internet to find the most current information. Use the search tool if the question requires up-to-date data or specific details not available in your general knowledge.
        """

    messages = [
        {"role": "system", "content": system_prompt}
    ]

    content_parts = [{"type": "text", "text": user_input_text}]
    if user_image:
        img_str = pil_image_to_base64(user_image, format="JPEG")
        content_parts.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{img_str}"}
        })

    messages.append({"role": "user", "content": content_parts})

    max_iterations = 5
    iteration_count = 0
    while iteration_count < max_iterations:
        try:
            completion = openai_client.chat.completions.create(
                model="google/gemini-2.5-flash",
                messages=messages,
                tools=[
                    {
                        "type": "function",
                        "function": {
                            "name": "search_internet",
                            "description": "Search the internet for up-to-date information.",
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "query": {"type": "string", "description": "The search query."}
                                },
                                "required": ["query"]
                            }
                        }
                    },
                    {
                        "type": "function",
                        "function": {
                            "name": "search_medical",
                            "description": "Search for medical information using specialized databases (e.g., scientific articles, health guidelines). Use this for clinical, research-based, or evidence-based queries.",
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "query": {"type": "string", "description": "The medical search query."}
                                },
                                "required": ["query"]
                            }
                        }
                    }
                ],
                tool_choice="auto"
            )

            response_message = completion.choices[0].message

            if response_message.tool_calls:
                messages.append(response_message)

                for tool_call in response_message.tool_calls:
                    function_name = tool_call.function.name
                    function_to_call = TOOL_MAPPING[function_name]
                    function_args = json.loads(tool_call.function.arguments)
                    function_response = function_to_call(**function_args)

                    messages.append({
                        "tool_call_id": tool_call.id,
                        "role": "tool",
                        "name": function_name,
                        "content": function_response,
                    })
                iteration_count += 1
            else:
                final_response = response_message.content
                break

        except Exception as e:
            print(f"Error during response generation: {e}")
            final_response = "Sorry, an error occurred while processing your request."
            break

    if iteration_count >= max_iterations:
        print("Warning: Maximum number of tool call iterations reached.")
        final_response = "Sorry, the request required too many steps. Please rephrase it."

    return final_response

def medical_support_agent_with_emotion(user_input_text: str, user_image_path: str = None):
    """
    Main function combining all components.
    """
    user_image = None
    if user_image_path:
        try:
            user_image = Image.open(user_image_path)
        except Exception as e:
            print(f"Error loading image: {e}")

    emotion = detect_emotion(user_input_text, user_image)
    print(f"[DEBUG] Detected Emotion: {emotion}")

    response = generate_response(user_input_text, user_image, emotion)

    return response, emotion

def medical_support_agent_without_emotion(user_input_text: str, user_image_path: str = None):
    """Main agent function NOT using emotional component."""
    user_image = None
    if user_image_path:
        try:
            user_image = Image.open(user_image_path)
        except Exception as e:
            print(f"Error loading image: {e}")

    print("[DEBUG] Not Using Emotion")
    response = generate_response(user_input_text, user_image, "No emotion", no_emotion=True)

    return response, "No emotion"

from PIL import Image

from src.agents.main_agent import (
    medical_support_agent_with_emotion,
    medical_support_agent_without_emotion,
)
from src.evaluation.evaluator import AgentEvaluator

if __name__ == "__main__":
    # Example usage run benchmark
    # evaluator = AgentEvaluator()
    # evaluator.run_comparison_evaluation_text_qa(sample_size=210_000)

    # Example direct agent call
    text_input = "I have a headache and feel dizzy."
    print(f"== Input prompt == {text_input}")
    response, emotion = medical_support_agent_with_emotion(text_input, user_image_path=None)
    print(f"== Response == {response}")
    print(f"== Emotion == {emotion}")

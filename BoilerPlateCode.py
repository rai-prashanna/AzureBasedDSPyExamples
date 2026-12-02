import os
import dspy
from dotenv import load_dotenv

load_dotenv()
# print("AZURE_OPENAI_ENDPOINT:", os.getenv("AZURE_OPENAI_ENDPOINT"))
# print("AZURE_OPENAI_API_KEY:", os.getenv("AZURE_OPENAI_API_KEY"))
dspy.configure(lm=dspy.LM('azure/'+os.getenv("AZURE_DEPLOYMENT_NAME")))

import dspy
class QA(dspy.Signature):
        """Answer the question as an expert in the topic."""
        topic: str = dspy.InputField()
        context: str = dspy.InputField()
        question: str = dspy.InputField()
        answer: str = dspy.OutputField()

qa = dspy.Predict(QA)

result = qa(
    topic="Physics",
    context="The speed of light is 300,000 km/s.",
    question="What is the speed of light?",
)

print(result.answer)

dspy.inspect_history(n=1)
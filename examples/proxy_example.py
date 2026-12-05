"""
Example of using Astra's OpenAI-compatible proxy.

The proxy transparently captures all OpenAI API calls.
"""

import openai

openai.api_base = "http://localhost:8001/v1"
openai.api_key = "your-openai-key"

response = openai.ChatCompletion.create(
    model="gpt-4",
    messages=[{"role": "user", "content": "What is 2+2?"}],
)

print("Response:", response.choices[0].message.content)
print("\n✓ This inference was automatically captured by Astra!")

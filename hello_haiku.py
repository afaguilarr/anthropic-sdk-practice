import anthropic
from dotenv import load_dotenv

# Load ANTHROPIC_API_KEY from the .env file in this folder.
load_dotenv()

client = anthropic.Anthropic()

response = client.messages.create(
    model="claude-haiku-5-5",
    max_tokens=256,
    messages=[
        {"role": "user", "content": "Hello, world!"}
    ],
)

for block in response.content:
    if block.type == "text":
        print(block.text)

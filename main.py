from agents import Agent, Runner, AsyncOpenAI, OpenAIChatCompletionsModel, RunConfig, function_tool
from dotenv import load_dotenv
import chainlit as cl
import os
import requests

# 🔑 Load environment variables
load_dotenv()
gemini_api_key = os.getenv("GEMINI_API_KEY")

# 🔧 Setup Gemini Client
external_client = AsyncOpenAI(
    api_key=gemini_api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/"
)

# 💬 Gemini Model Setup
model = OpenAIChatCompletionsModel(
    model="gemini-2.0-flash",
    openai_client=external_client
)

# ⚙️ Run Config
config = RunConfig(
    model=model,
    model_provider=external_client,
    tracing_disabled=True
)

# 🔗 Product Fetching Tool
@function_tool
def get_products():
    """
    Fetch products from external API.
    """
    url = "https://template-03-api.vercel.app/api/products"
    try:
        response = requests.get(url)
        response.raise_for_status()
        products = response.json()
        return products
    except requests.RequestException as e:
        return {"error": str(e)}

# 🛍️ Create the Agent
agent = Agent(
    name="Shopping Agent",
    instructions="""Act as a helpful shopping agent. Show me the available products and suggest one that's practical or popular among customers.""",
    tools=[get_products]
)

# 👋 On Chat Start
@cl.on_chat_start
async def start_message():
    await cl.Message(content="🛒 Welcome to the **Shopping Agent**!\nAsk me for product suggestions.").send()

# 💬 Handle Messages
@cl.on_message
async def my_message(msg: cl.Message):
    user_input = msg.content
    response = await Runner.run(agent, user_input, run_config=config)

    # 🧾 Product List Display
    if isinstance(response.final_output, list) and response.final_output:
        formatted = ""
        for product in response.final_output[:5]:
            formatted += f"""
### 🛒 {product.get('name', 'No Name')}

💰 **Price:** ${int(product.get('price', 0)):,}  
📝 **Description:** {product.get('description', 'No description available.')}  
🖼️ ![Product Image]({product.get('image', '')})  
---
"""
        await cl.Message(content=formatted).send()
    elif isinstance(response.final_output, dict) and "error" in response.final_output:
        await cl.Message(content=f"⚠️ Error fetching products: {response.final_output['error']}").send()
    else:
        await cl.Message(content=f"🤖 {response.final_output}").send()

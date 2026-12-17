# from langchain.chat_models import init_chat_model
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain.agents import create_agent
import logging
from tenacity import (
    retry, 
    stop_after_attempt, 
    wait_exponential,
    before_sleep_log,
    retry_if_exception
    )


load_dotenv()



def get_weather(city:str):
    """Get the weather for a given city."""
    return {"condition":"sunny", "temperature":30}

def get_location():
    """Get the User's location"""
    return {"city": "Hyderabad"}

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    # model="gemini-4-hydrogen",
    # temperature=0.7,
)

system_prompt = """ you are a helpful weather assistant.
Your workflow is as follows:
    1.if the user asks for the weather with city the run get_weather() tool and return
    2.if the user asks for the weather without city then run get_location() tool and then run get_weather() 
    3.search for the related country of the given city and return the state and country name with city and weather details
"""

# response = model.invoke(f"which food item have more protein content:{text}")
agent = create_agent(
    model=llm,
    tools=[get_weather, get_location],
    system_prompt=system_prompt,
)


logger = logging.getLogger(__name__)

@retry(
    retry = retry_if_exception(lambda error: getattr(error, "code",None)==503),
    wait = wait_exponential(multiplier=1,min=1, max=8),
    stop = stop_after_attempt(3),
    before_sleep = before_sleep_log(logger, logging.WARNING),
    reraise = True
)
def invoke_agent(user_input):
    return agent.invoke({"messages":[{'role':"user",'content':user_input}]})
if __name__ == "__main__":
    user_input= input("enter your question:")
    response = invoke_agent(user_input)
    print(response['messages'][-1].content[0]['text'])
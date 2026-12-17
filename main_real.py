# from langchain.chat_models import init_chat_model
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain.agents import create_agent
import logging
import os
import requests
from tenacity import (
    retry, 
    stop_after_attempt, 
    wait_exponential,
    before_sleep_log,
    retry_if_exception
    )
from langgraph.checkpoint.memory import InMemorySaver

load_dotenv()



def get_weather(city:str):
    """Get the weather for a given city."""
    api_key = os.getenv("OPEN_WEATHER_API_KEY")
    if not api_key:
        raise RuntimeError("OPEN_WEATHER_API_KEY is not set")

    fahrenheit_cities = {("phoenix", "us"), ("miami", "us"), ("las vegas", "us"), ("houston", "us"), ("new orleans", "us"),("chicago", "us")}
    base_url = "https://api.openweathermap.org/data/2.5/weather"
    params ={
        "appid": api_key,
        "q":city,
        "units":"metric"
    }
    response = requests.get(base_url, params=params, timeout=10)
    response.raise_for_status()
    data = response.json()
    location = (
        data.get("name", "").strip().casefold(),
        data.get("sys", {}).get("country", "").strip().casefold(),
    )
    use_fahrenheit = location in fahrenheit_cities
    main = data.get("main", {})
    weather = data.get("weather") or []
    if "temp" not in main or "feels_like" not in main or "humidity" not in main or not weather:
        raise ValueError("Weather API response is missing required weather details")

    temperature_unit = "°F" if use_fahrenheit else "°C"

    def convert_temperature(value):
        return value * 9 / 5 + 32 if use_fahrenheit else value

    return {
        "city": data.get("name", city),
        "country": data.get("sys", {}).get("country", ""),
        "temperature": round(convert_temperature(main["temp"]), 1),
        "feels_like": round(convert_temperature(main["feels_like"]), 1),
        "humidity": main["humidity"],
        "description": weather[0].get("description", "Unavailable"),
        "temperature_unit": temperature_unit,
    }


def get_location():
    """Get the User's location"""
    response = requests.get(
        "https://ipinfo.io/json/",
        headers={"User-Agent": "weather-assistant/1.0"},
        timeout=10,
    )
    response.raise_for_status()
    data = response.json()
    city = data.get("city")
    country = data.get("country")
    if not city or not country:
        raise ValueError("Could not determine the current city and country")
    return f"{city},{country}"

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    # model="gemini-4-hydrogen",
    # temperature=0.7,
)

system_prompt = """You are a helpful weather assistant.
For a weather request:
1. If the user names a city, call get_weather with that city.
2. If the user does not name a city, call get_location, then call get_weather with the returned location.
3. Use only the values returned by get_weather. Report the city and country, temperature with its unit,
   feels-like temperature, humidity, and weather description.
4. Do not report API metadata, identifiers, or fields not returned by get_weather.
Keep the response concise and user-friendly.
"""

# response = model.invoke(f"which food item have more protein content:{text}")
agent = create_agent(
    model=llm,
    tools=[get_weather, get_location],
    system_prompt=system_prompt,
    checkpointer = InMemorySaver()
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
    return agent.invoke(
        {"messages": [{"role": "user", "content": user_input}]},
        config={"configurable": {"thread_id": "weather-assistant"}},
    )


def assistant_text(result):
    content = result["messages"][-1].content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        text_parts = [
            part if isinstance(part, str) else part.get("text", "")
            for part in content
            if isinstance(part, (str, dict))
        ]
        text = "\n".join(part for part in text_parts if part)
        if text:
            return text
    raise ValueError("The assistant returned no displayable text")


if __name__ == "__main__":
    user_input= input("enter your question:")
    response = invoke_agent(user_input)
    print(assistant_text(response))
    user_input2= input("enter your question:")
    response2 = invoke_agent(user_input2)
    print(assistant_text(response2))
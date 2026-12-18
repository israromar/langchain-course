from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama
from langchain_tavily import TavilySearch


class Source(BaseModel):
    """Schema for a source used by the agent"""

    url: str = Field(description="The URL of the source")


class AgentResponse(BaseModel):
    """Schema for agent response"""

    answer: str = Field(description="The agent's answer to the agent query")
    sources: list[Source] = Field(
        default_factory=list, description="List of sources used to generate response"
    )


llm = ChatOllama(model="qwen3.5:4b", temperature=0, num_ctx=8192)

tools = [TavilySearch(max_results=5)]

agent = create_agent(model=llm, tools=tools, response_format=AgentResponse)


def main():
    print("Hello from langchain-course!")

    result = agent.invoke(
        {
            "messages": [
                HumanMessage(
                    content="""
                Find 3 current AI Engineer job postings in Islamabad, Pakistan
                that require or prefer LangChain experience.

                Include job title, company, location, required skills,
                experience, salary (if available), and application URL.
            """
                )
            ]
        }
    )

    print(result["messages"][-1].content)


if __name__ == "__main__":
    main()

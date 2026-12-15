from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate

# from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama

load_dotenv()


def main():
    print("Hello from langchain-course!")

    topic = """
    AI usage in Healthcare: How usage of AI can make health-care services
    more efficient and more effective, and can make the process more
    convenient for patients and front desk workers?
    """

    prompt_template = """
    Given the topic {topic}, I want you to:
    1. Write a short summary.
    2. Write two interesting facts about this topic.
    """

    summary_prompt_template = PromptTemplate(
        input_variables=["topic"], template=prompt_template
    )

    llm = ChatOllama(temperature=0, model="qwen3.5:4b")
    # llm = ChatOllama(temperature=0, model="gemma3:270m")
    chain = summary_prompt_template | llm
    response = chain.invoke(input={"topic": topic})

    print(response.content)
    print(response.usage_metadata)
    print(response.response_metadata)


if __name__ == "__main__":
    main()

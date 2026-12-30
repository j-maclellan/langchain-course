from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama


load_dotenv()


def main():
    print("Hello from langchain-course!")

    information = """
    Fidel Alejandro Castro Ruz[b] (13 August 1926 – 25 November 2016) was a Cuban revolutionary and politician who was the leader of Cuba from 1959 to 2008. 
    He served as prime minister from 1959 to 1976, president from 1976 to 2008, and first secretary of the Communist Party of Cuba from 1965 until 2011. 
    Ideologically a Marxist–Leninist and Cuban nationalist, under his administration, Cuba became a one-party communist state; industry and business were nationalized, and socialist reforms were implemented throughout society.
    """

    summary_template = """
    given the information {information} about a person, I want you to create:
    1. a shourt summary
    2. two interesting facts about them
    """

    summary_prompt_template = PromptTemplate(
        input_variables=["information"], template=summary_template
    )


    llm = ChatOllama(temperature=0, model="gemma3:latest")
    chain = summary_prompt_template | llm
    
    response = chain.invoke(input={"information": information})
    print(response.content)

if __name__ == "__main__":
    main()

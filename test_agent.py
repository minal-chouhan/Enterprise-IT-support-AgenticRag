
from app.rag.workflow import ask


def test_agent():

    question = "How can an employee reset their password?"

    print("\nUSER QUESTION:")
    print(question)

    print("\nRUNNING AGENTIC RAG...\n")

    result = ask(question)

    print("=" * 50)
    print("FINAL ANSWER")
    print("=" * 50)
    print(result["answer"])

    print("\nSOURCE USED:")
    print(result["source_used"])

    print("\nKB GRADE:")
    print(result["kb_grade"])

    print("\nWEB GRADE:")
    print(result["web_grade"])

    print("\nTRACE:")
    for step in result["trace"]:
        print(" ->", step)

    print("\nCITATIONS:")
    for citation in result["citations"]:
        print(citation)

    print("\nRETRY COUNT:")
    print(result["retry_count"])


if __name__ == "__main__":
    test_agent()

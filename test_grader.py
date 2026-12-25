
from app.rag.workflow import llm
from app.rag.state import EvidenceGrade, RouteDecision


def test_evidence_grader():

    print("\nTesting EvidenceGrade...")

    grader = llm().with_structured_output(
        EvidenceGrade,
        method="function_calling"
    )

    result = grader.invoke("""
    You are an IT evidence evaluator.

    Question:
    How can an employee reset their password?

    Evidence:
    Employees can reset passwords through
    the company's self-service password portal.

    Return good if sufficient, otherwise weak.
    """)

    print("Result:", result)
    print("Grade:", result.grade)

    assert result.grade == "good"

    print("EvidenceGrade test PASSED!")


def test_router():

    print("\nTesting RouteDecision...")

    router = llm().with_structured_output(
        RouteDecision,
        method="function_calling"
    )

    result = router.invoke("""
    An employee cannot connect to the company VPN.
    Choose the appropriate route.
    """)

    print("Result:", result)
    print("Route:", result.route)

    assert result.route == "kb"

    print("RouteDecision test PASSED!")


if __name__ == "__main__":

    test_evidence_grader()
    test_router()

    print("\nAll structured output tests completed!")

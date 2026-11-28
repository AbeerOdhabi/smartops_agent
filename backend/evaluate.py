import json
from pathlib import Path

from .rag_core import ask_smartops


def load_test_cases():
    questions_path = Path(__file__).with_name("evaluation_questions.json")
    with questions_path.open(encoding="utf-8") as questions_file:
        return json.load(questions_file)


def main():
    test_cases = load_test_cases()
    if not test_cases:
        raise ValueError("No evaluation questions were found.")

    correct = 0
    for test_case in test_cases:
        question = test_case["question"]
        expected = test_case["expected"]
        result = ask_smartops(question)
        answer = result["answer"]

        print("\n========================")
        print("Question:", question)
        print("Expected:", expected)
        print("Answer:", answer)

        if expected.lower() in answer.lower():
            print("Result: PASS")
            correct += 1
        else:
            print("Result: FAIL")

    accuracy = correct / len(test_cases) * 100
    print("\n========================")
    print("EVALUATION SUMMARY")
    print("========================")
    print(f"Correct: {correct}/{len(test_cases)}")
    print(f"Accuracy: {accuracy:.2f}%")


if __name__ == "__main__":
    main()

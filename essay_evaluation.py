from dotenv import load_dotenv
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from pydantic import BaseModel, Field

load_dotenv()

model = ChatNVIDIA(
    model="nvidia/nemotron-3.5-super-vl-120b-a12b",
    max_completion_tokens=8192,
)

topic_model = ChatNVIDIA(
    model="nvidia/nemotron-3.5-super-vl-120b-a12b",
    max_completion_tokens=256,
    model_kwargs={"chat_template_kwargs": {"enable_thinking": False}},
)


class EvaluationSchema(BaseModel):
    clarity_of_thought: int = Field(
        description="Marks from 0 to 5 for clarity of thought and logical flow."
    )
    depth_of_analysis: int = Field(
        description="Marks from 0 to 5 for depth of analysis, balance, and UPSC-relevant examples."
    )
    language_and_grammar: int = Field(
        description="Marks from 0 to 5 for language, vocabulary, and grammar."
    )


class FeedbackSchema(BaseModel):
    feedback: str = Field(
        description="A 5-point feedback summary with actionable improvements based on the essay and criterion scores."
    )


eval_model = model.with_structured_output(EvaluationSchema)
feedback_model = model.with_structured_output(FeedbackSchema)


def clamp_score(score: int) -> int:
    return max(0, min(5, score))


def generate_topic() -> str:
    response = topic_model.invoke(
        "Generate a one- or two-word philosophical or socio-economic essay topic "
        "for a UPSC aspirant to practice. Return only the topic."
    )
    return str(response.content).strip()


def read_essay(topic: str) -> str:
    print(f"\nWrite your essay on '{topic}' (type END on a new line when finished):")
    lines = []
    while True:
        line = input()
        if line.strip().upper() == "END":
            break
        lines.append(line)
    return "\n".join(lines).strip()


def evaluate_essay(essay: str, topic: str) -> EvaluationSchema:
    prompt = (
        f"You are a strict UPSC CSE essay evaluator.\n"
        f"Topic: {topic}\n\n"
        f"Essay:\n{essay}\n\n"
        "Score strictly on a 0–5 integer scale for:\n"
        "1. clarity_of_thought\n"
        "2. depth_of_analysis\n"
        "3. language_and_grammar\n"
        "Award 0 if the text is off-topic or lacks meaningful content."
    )
    result = eval_model.invoke(prompt)
    if result is None:
        raise ValueError("Model did not return a valid evaluation.")

    result.clarity_of_thought = clamp_score(result.clarity_of_thought)
    result.depth_of_analysis = clamp_score(result.depth_of_analysis)
    result.language_and_grammar = clamp_score(result.language_and_grammar)
    return result


def generate_feedback(scores: EvaluationSchema, total: int, essay: str, topic: str) -> str:
    prompt = (
        f"Topic: {topic}\n"
        f"Scores: Clarity={scores.clarity_of_thought}/5, "
        f"Depth={scores.depth_of_analysis}/5, "
        f"Language & Grammar={scores.language_and_grammar}/5, "
        f"Total={total}/15.\n\n"
        f"Essay:\n{essay}\n\n"
        "Provide a concise 5-point feedback summary with specific improvements targeting the weakest areas."
    )
    result = feedback_model.invoke(prompt)
    if result is None:
        raise ValueError("Model did not return valid feedback.")
    return result.feedback


def main() -> None:
    topic = generate_topic()

    while True:
        essay = read_essay(topic)
        if not essay:
            print("Essay cannot be empty. Please try again.")
            continue

        print("Calculating Scores.....")
        scores = evaluate_essay(essay, topic)
        total = (
            scores.clarity_of_thought
            + scores.depth_of_analysis
            + scores.language_and_grammar
        )

        print("\n--- Score Breakdown ---")
        print(f"Clarity of Thought: {scores.clarity_of_thought}/5")
        print(f"Depth of Analysis:  {scores.depth_of_analysis}/5")
        print(f"Language & Grammar: {scores.language_and_grammar}/5")
        print(f"Total Score:        {total}/15")

        if total > 10:
            print("\nWell done!")
            break

        print("Generating Feedback......")
        feedback = generate_feedback(scores, total, essay, topic)
        print(f"\n--- Feedback ---\n{feedback}")

        choice = input(
            "\nEnter 1 to retry this topic, 2 for a new topic, or anything else to exit: "
        ).strip()
        if choice == "1":
            continue
        elif choice == "2":
            topic = generate_topic()
        else:
            print("Exited.")
            break


if __name__ == "__main__":
    main()

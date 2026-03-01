from qa_evaluator.models import QuestionInput, QuestionEvaluation
from shared.enums import Rating
from shared.models import DimensionScore


def test_question_input_fields():
    q = QuestionInput(
        question_id="q1",
        question_text="What is Python?",
        reference_answer="A programming language",
        candidate_answer="A snake",
    )
    assert q.question_id == "q1"
    assert q.reference_answer.startswith("A programming")


def test_question_evaluation_fields_and_score_by_id():
    knowledge = DimensionScore("knowledge", "Knowledge", Rating.MEETS, "ok", 0.5, True)
    reasoning = DimensionScore("reasoning", "Reasoning", Rating.MEETS, "ok", 0.3, True)
    comms = DimensionScore("communication", "Communication", Rating.EXCEEDS, "great", 0.2, True)

    eval_obj = QuestionEvaluation(
        question_id="q1",
        question_text="What is Python?",
        reference_answer="A programming language",
        candidate_answer="A snake",
        dimension_scores=[knowledge, reasoning, comms],
        weighted_score=4.2,
        all_valid=True,
    )

    assert eval_obj.weighted_score == 4.2
    assert eval_obj.all_valid is True
    scores = eval_obj.score_by_id()
    assert scores["knowledge"] is knowledge
    assert scores["communication"] is comms

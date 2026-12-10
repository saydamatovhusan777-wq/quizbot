import re

from bot import TEST_SIZES, available_test_sizes, quizzes, start_quiz
from quiz_data import (
    CATEGORY_LABELS,
    LEVEL_LABELS,
    QUESTION_COUNTS,
    QUESTIONS,
    QUESTIONS_BY_CATEGORY,
    QUESTIONS_BY_LEVEL,
    answer_question,
    result_message,
)


def test_questions_are_ready():
    assert len(QUESTIONS) > 0
    assert all(0 <= question.answer < len(question.options) for question in QUESTIONS)


def test_all_categories_and_levels_have_valid_questions():
    expected_levels = {"A1.1", "A1.2", "A2.1", "A2.2", "B1", "B2", "C1", "C2"}
    assert set(CATEGORY_LABELS) == {"vocab", "grammar"}
    assert set(QUESTIONS_BY_CATEGORY) == {"vocab", "grammar"}
    assert set(QUESTIONS_BY_LEVEL) == expected_levels
    assert set(QUESTION_COUNTS) == expected_levels
    assert set(LEVEL_LABELS) == expected_levels

    for category in CATEGORY_LABELS:
        assert set(QUESTIONS_BY_CATEGORY[category]) == expected_levels
        for level, questions in QUESTIONS_BY_CATEGORY[category].items():
            assert len(questions) > 0
            seen_texts = set()
            for question in questions:
                assert 1 <= len(question.text) <= 280
                assert len(question.options) == 3
                assert len(set(question.options)) == 3
                assert all(1 <= len(option) <= 100 for option in question.options)
                assert 0 <= question.answer < 3
                assert len(question.explanation) <= 200
                key = question.text.casefold()
                assert key not in seen_texts
                seen_texts.add(key)


def test_available_test_sizes_fit_category_and_level():
    assert TEST_SIZES[:12] == (10, 15, 20, 30, 40, 50, 60, 70, 80, 90, 100, 150)
    for category in CATEGORY_LABELS:
        for level, questions in QUESTIONS_BY_CATEGORY[category].items():
            sizes = available_test_sizes(category, level)
            assert len(sizes) > 0
            assert all(1 <= size <= len(questions) for size in sizes)
            assert sizes[-1] == len(questions) or sizes[-1] in TEST_SIZES


def test_answer_question():
    question = QUESTIONS[0]
    assert answer_question(question, question.answer)
    assert not answer_question(question, (question.answer + 1) % len(question.options))


def test_no_meaning_token_collisions_in_vocab():
    def tokens(text: str) -> set[str]:
        return {part.strip().casefold() for part in re.split(r"[,;/]", text) if len(part.strip()) >= 3}

    for level, questions in QUESTIONS_BY_CATEGORY["vocab"].items():
        for question in questions:
            answer_tokens = tokens(question.options[question.answer])
            for idx, option in enumerate(question.options):
                if idx == question.answer:
                    continue
                assert not (answer_tokens & tokens(option)), f"{level}: {question.text} -> {question.options}"


def test_start_quiz_cancels_previous_active_quiz():
    import asyncio

    async def runner():
        first = start_quiz(999999, "vocab", "A1.1", 12345, "@tester", 10)
        second = start_quiz(999999, "grammar", "A1.1", 12345, "@tester", 10)
        assert first.finished is True
        assert second.finished is False
        assert quizzes.get(999999) is second
        quizzes.pop(999999, None)

    asyncio.run(runner())


def test_no_duplicate_subjects_in_single_quiz():
    import asyncio

    for level, questions in QUESTIONS_BY_CATEGORY["vocab"].items():
        subjects = [question.subject for question in questions]
        assert len(set(subjects)) == len(questions), f"Duplicate subject in vocab {level}"

    async def runner():
        quiz = start_quiz(888888, "grammar", "B2", 12345, "@tester", 30)
        subjects = [question.subject for question in quiz.questions]
        assert len(set(subjects)) == 30
        quizzes.pop(888888, None)

    asyncio.run(runner())


def test_result_message():
    assert "5/5" in result_message(5, 5)
    assert "0%" in result_message(0, 5)

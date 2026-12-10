import main


HEADER = (
    "Year Major SubjectCode Unit Chapter Section QuestionType BTLevel COs "
    "DifficultyLevel Question Answer A Answer B Answer C Answer D Correct Answer "
    "Mark ASSESSMENT Entered By"
)


def pdf_row(unit, section, marks, chapter=1, question="Sample question"):
    if marks == 1:
        tail = "B 1 TEST 2"
    else:
        tail = f"{marks} TEST 2"
    question_type = "Objective" if section == "A" else "Descriptive"
    return (
        f"2023 UG08 231AIV27 {unit} {chapter} {section} {question_type} Apply CO5 "
        f"Moderate {question} {tail}"
    )


def test_question_bank_scope_uses_explicit_unit_and_marks_columns():
    text = "\n".join([
        "[Page 1]",
        HEADER,
        pdf_row(3, "C", 12),
        "[Page 2]",
        pdf_row(4, "C", 12),
        "[Page 3]",
        pdf_row(5, "B", 4),
        *[pdf_row(5, "C", 12, chapter=index) for index in range(1, 14)],
    ])

    records = main._question_bank_rows(text)
    assert len(records) == 16
    assert sorted({row["unit"] for row in records}) == [3, 4, 5]
    assert sum(row["unit"] == 5 and row["marks"] == 12 for row in records) == 13

    clarification = main._question_bank_scope_check(
        "These are question bank answers for my sem exam. Give all 12 marks answers for Unit 1.",
        [{"file_name": "question bank.pdf", "text": text}],
    )
    assert clarification["match_count"] == 0
    assert "no Unit 1 rows" in clarification["clarification"]
    assert "Unit 5: 13" in clarification["clarification"]
    assert "question bank.pdf · Page 3" in clarification["clarification"]


def test_matching_question_bank_scope_instructs_model_to_answer_only_exact_rows():
    text = "\n".join([
        "[Page 1]",
        HEADER,
        pdf_row(4, "C", 12),
        "[Page 2]",
        pdf_row(5, "B", 4),
        pdf_row(5, "C", 12, chapter=1),
        pdf_row(5, "C", 12, chapter=2),
    ])

    scope = main._question_bank_scope_check(
        "Give all 12-mark answers for Unit 5 in simple bullet points.",
        [{"file_name": "question bank.pdf", "text": text}],
    )

    assert scope["clarification"] == ""
    assert scope["match_count"] == 2
    assert "exactly 2 matching row(s)" in scope["instruction"]
    assert "do not include rows from other units" in scope["instruction"]
    assert "question bank.pdf · Page 2" in scope["instruction"]


def test_scope_clarification_does_not_call_ollama(fake_ollama):
    chat_id = main.create_chat("Question bank check")
    text = "\n".join([
        "[Page 1]",
        HEADER,
        pdf_row(3, "C", 12),
        "[Page 2]",
        pdf_row(4, "C", 12),
        "[Page 3]",
        pdf_row(5, "C", 12),
    ])
    scope = main._question_bank_scope_check(
        "Answer all 12-mark questions in Unit 1 from this question bank.",
        [{"file_name": "question bank.pdf", "text": text}],
    )

    events = list(main.stream_ollama_reply(
        chat_id,
        [{"role": "user", "content": "Answer Unit 1."}],
        "test-local-model",
        None,
        attachment_data={"question_bank_scope": scope},
    ))

    assert len(fake_ollama) == 0
    assert any("no Unit 1 rows" in event for event in events)
    assert "Unit 3, Unit 4, Unit 5" in main.get_chat_history(chat_id)[-1][2]


def test_unstructured_text_does_not_trigger_question_bank_guard():
    result = main._question_bank_scope_check(
        "Give all 12-mark answers for Unit 1.",
        [{"file_name": "notes.txt", "text": "Unit 1 is about speech and language."}],
    )
    assert result is None

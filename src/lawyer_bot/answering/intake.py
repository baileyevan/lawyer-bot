"""Intake (brief R20): fixed follow-up questions per Practice Area, asked once before an
Issue Assessment. They come from code, not the model, so they are the same every time."""

INTAKE_QUESTIONS: dict[str, tuple[str, ...]] = {
    "personal_injury": (
        "When did the accident or injury happen?",
        "Were you hurt, and did you get medical treatment?",
        "Is there anything in writing, such as a police report, medical bills or letters "
        "from an insurance company?",
        "Who else was involved, and do you know whether they had insurance?",
    ),
    "landlord_tenant": (
        "When did this happen, and when did you move in or out?",
        "Do you have a written lease, and does it say anything about this?",
        "Is there anything in writing, such as notices, letters, texts or a list of damages?",
        "How much money is involved, such as the rent or the deposit?",
    ),
    "debt_consumer": (
        "When did this happen?",
        "Who are you dealing with: the original lender or seller, a debt collector, or "
        "someone else?",
        "Is there anything in writing, such as a contract, letters, receipts or a record of calls?",
        "How much money is involved?",
    ),
    "employment": (
        "When did this happen, and do you still work there?",
        "About how many people work for the employer?",
        "Is there anything in writing, such as a contract, pay stubs, emails or a "
        "termination letter?",
        "Did you report the problem to anyone at work or to a government agency?",
    ),
}

GENERIC_INTAKE_QUESTIONS: tuple[str, ...] = (
    "When did this happen?",
    "Is there anything in writing, such as letters, contracts or notices?",
    "Who else was involved?",
)

INTAKE_INTRO = "Before I give you an Issue Assessment, a few questions about the facts:"
INTAKE_OUTRO = (
    "Answer them in one message, or skip the follow-up questions to get the Issue "
    "Assessment without them (in the terminal chat, type /skip). Leave out names, account "
    "numbers and other personal details."
)


def intake_questions(practice_area: str | None) -> tuple[str, ...]:
    """The follow-up questions for the Practice Area, or the generic set of three."""
    return INTAKE_QUESTIONS.get(practice_area or "", GENERIC_INTAKE_QUESTIONS)


def intake_text(questions: tuple[str, ...]) -> str:
    """The Intake reply: an introduction, the numbered questions and how to answer."""
    numbered = [f"{number}. {question}" for number, question in enumerate(questions, start=1)]
    return "\n".join([INTAKE_INTRO, *numbered, INTAKE_OUTRO])

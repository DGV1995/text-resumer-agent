from openai import OpenAI

llm = OpenAI()


def resume_text(raw: str) -> str:
    """
    Summarize a text, returning main points and a brief explanation of each of them.
    """

    messages = [
        {
            "role": "system",
            "content": "You are a helpful assistant tasked with resuming a long text. Return principal points and a summary of each of them **in one line**.",
        },
        {"role": "user", "content": raw},
    ]

    response = llm.chat.completions.create(
        model="gpt-4o-mini", messages=messages, temperature=0.7
    )

    return response.choices[0].message.content


def markdown_text(text: str) -> str:
    """
    Transform a normal text into Mardown.
    """

    messages = [
        {
            "role": "system",
            "content": "You are a helpful assistant tasked with transforming a text into a Mardown friendly output.",
        },
        {"role": "user", "content": text},
    ]

    response = llm.chat.completions.create(
        model="gpt-4o-mini", messages=messages, temperature=0.7
    )

    return response.choices[0].message.content


tools = [resume_text, markdown_text]

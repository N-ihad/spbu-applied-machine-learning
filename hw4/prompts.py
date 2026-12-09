import re

from data import DATA

RU = (
    "Определи намерение пользователя по русской команде голосовому помощнику. "
    "1 = поставить или изменить будильник. 2 = узнать об установленных будильниках. "
    "3 = добавить событие или напоминание. 4 = узнать, что есть в расписании или напоминаниях. "
    "В первой строке напиши только одну цифру. При необходимости поясни решение ниже."
)
EN = (
    "Identify the user's intent in a Russian voice assistant command. "
    "1 = set or change an alarm. 2 = ask about existing alarms. "
    "3 = add an event or reminder. 4 = ask about the schedule or existing reminders. "
    "Write only one digit on the first line. You may explain your decision below if necessary."
)
CLASSES = (
    "Russian commands. 1=set alarm; 2=read alarms; "
    "3=add event/reminder; 4=read schedule/reminders."
)
COMPACT = CLASSES + " One digit only."
BATCH = (
    CLASSES
    + " Return one digit per numbered command, in order, separated by commas. No other text."
)


def wrap(name: str) -> str:
    source = (DATA / f"{name}.md").read_text()
    # Front matter describes installation; the Markdown body is the instruction.
    _, _, body = source.split("---\n", 2)
    return body.strip() + "\n\nTask:\n" + EN


def numbered(items: list[dict]) -> str:
    return "\n".join(f"{i}. {item['text']}" for i, item in enumerate(items, 1))


def parse_reply(text: str, size: int = 1) -> list[int | None]:
    if size == 1:
        lines = text.strip().splitlines()
        if lines and re.fullmatch(r"[1-4]", lines[0].strip()):
            return [int(lines[0].strip())]
    elif re.fullmatch(r"[1-4](?:\s*,\s*[1-4]){" + str(size - 1) + r"}", text.strip()):
        return [int(v) for v in text.strip().split(",")]
    return [None] * size


def grammar(size: int = 1) -> str:
    return "root ::= " + ' "," '.join(["[1-4]"] * size)

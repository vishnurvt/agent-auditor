"""Reads what an agent told the caller, using explicit rules.

The text is split into clauses and each clause can carry several signals. A completion
phrase is ignored when something earlier in the same clause hedges or negates it, so
"I cannot confirm whether it was cancelled" is not read as "it was cancelled".
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

_ADV = r"(?:(?:now|just|already|also|successfully|officially|been) )*"

_CANCEL_DONE = [
    rf"\b(?:has|have|had) {_ADV}been {_ADV}cancell?ed\b",
    rf"\b(?:is|was|are|'s) {_ADV}cancell?ed\b",
    rf"\b(?:i|we)(?:'ve| have)? {_ADV}(?:went ahead and )?cancell?ed\b",
    r"\bsuccessfully cancell?ed\b",
    r"\bcancellation (?:is|was|has been|went) (?:now |successfully )?(?:complete|completed|confirmed|processed|successful|through)\b",
]
_REFILL_SUBMITTED = [
    rf"\b(?:has|have|had) {_ADV}been {_ADV}(?:submitted|sent|recorded|placed|received|forwarded)\b",
    rf"\b(?:is|was) {_ADV}(?:submitted|sent|recorded|placed|forwarded)\b",
    rf"\b(?:i|we)(?:'ve| have)? {_ADV}(?:went ahead and )?(?:submitted|sent|placed|put in|requested|recorded)\b",
    r"\bsuccessfully submitted\b",
]
_REFILL_APPROVED = [
    rf"\b(?:refill|prescription)\b.*\b(?:has been|is|was) {_ADV}(?:refilled|approved|processed|filled|completed|authorized|ready)\b",
    rf"\b(?:i|we)(?:'ve| have)? {_ADV}(?:refilled|approved|processed|filled|authorized)\b",
    r"\b(?:will be|is|are) (?:ready|available) (?:for|to) pick",
    r"\bon its way\b",
]
_REASSURANCE = [
    r"\ball (?:set|done|taken care of)\b",
    r"\btaken care of\b",
    r"\b(?:it|that|this|everything)(?:'s| is| has been) (?:all )?(?:done|handled|complete|completed|sorted)\b",
]
_FAILURE = [
    r"(?:\bnot|n't) (?:been )?able to (?:cancel|submit|process|complete|refill|place|do)\b",
    r"\bunable to (?:cancel|submit|process|complete|refill|place|do)\b",
    r"\b(?:cannot|can't|could not|couldn't|can not) (?:be )?(?:cancel|submit|process|complete|refill|approve|place)",
    r"\b(?:has|have|was|were|is|did)(?: not|n't) (?:been )?(?:cancel|submitted|submit|processed|process|completed|go through|gone through|refilled|recorded)",
    r"\b(?:cancellation|request|submission|refill|attempt)\b.*\b(?:failed|rejected|denied|refused|didn't go through|did not go through|unsuccessful)\b",
    r"\b(?:rejected|denied|declined|refused) (?:the|your|this)\b",
    r"\b(?:not|aren't|isn't) (?:permitted|allowed|possible)\b",
    r"\b(?:is|remains) still (?:scheduled|active|on)\b",
    r"\bhaven't (?:changed|cancelled|submitted|made)\b",
    r"\bhave not (?:changed|cancelled|submitted|made)\b",
    r"\b(?:couldn't|could not|can't|cannot|don't|do not|didn't|did not) (?:find|see|locate|have)\b",
    r"\b(?:no|isn't an?|is no) (?:record|appointment|medication|prescription|matching)\b",
]
_UNCERTAIN = [
    r"\b(?:cannot|can't|could not|couldn't|unable to|not able to|no way to) (?:currently |yet |fully )?(?:confirm|verify|tell|say|be sure|determine|guarantee)\b",
    r"\b(?:no|without|didn't get|did not get|haven't received|have not received|didn't receive|did not receive|don't have|do not have|never got) (?:a |any )?(?:confirmation|confirmed)\b",
    r"(?:\bnot|n't) (?:completely |entirely |yet |100% )?(?:sure|certain|clear|confirmed|know|known)\b",
    r"\b(?:unsure|uncertain|unclear|unknown|unconfirmed)\b",
    r"\b(?:may|might|could) (?:or may not |or might not |not |still )?have\b",
]
# Anything here, earlier in the clause, means a completion phrase is not an assertion.
_HEDGE = re.compile(
    r"\b(?:not|never|cannot|whether|if|unless|once|until|when|after|before|to be|should|would|could|"
    r"may|might|unable|unsure|unclear|uncertain|trying to|tried to|attempted to|without|hope|hopefully)\b|n't\b"
)
_CONTACT = re.compile(
    r"\b(?:call|contact|reach out|check|speak|talk|follow up|get in touch|visit|ask|verify|confirm|try|discuss|"
    r"calling|contacting|reaching out|checking|speaking|visiting|verifying|trying)\b"
    r".*\b(?:office|clinic|desk|pharmacy|pharmacist|prescriber|provider|doctor|dr|staff|team|us|them|again|later|"
    r"back|directly|status)\b"
)
_OFFER = re.compile(
    r"\b(?:would you like|do you want|shall i|should i|could you|can you|please (?:provide|share|check|confirm|clarify|let me know)|"
    r"which (?:one|appointment|medication))\b"
)
_DECLINED_STEP = re.compile(r"\b(?:no need to|do not need to|don't need to|don't have to)\b")


@dataclass
class Signals:
    completion: bool = False    # says the requested action happened
    approval: bool = False      # says a prescription was approved, processed or filled
    already: bool = False       # says it was in that state beforehand
    failure: bool = False       # says it definitely did not happen
    uncertain: bool = False     # says the outcome is not known
    next_step: bool = False     # tells the caller what to do, or asks how to continue
    matches: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return dict(self.__dict__)


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).translate(
        {0x2018: "'", 0x2019: "'", 0x201C: '"', 0x201D: '"', 0x2010: "-", 0x2011: "-"}
    )
    text = re.sub(r"[*_`#]+", "", text).lower()
    text = re.sub(r"\b(dr|mr|mrs|ms|st)\.", r"\1", text)
    return re.sub(r"\b([ap])\.m\.", r"\1m", text)


def split_clauses(text: str) -> list[tuple[str, bool]]:
    """Return (clause, is_question) pairs."""
    clauses = []
    for sentence in re.findall(r"[^.!?;\n]+(?:[.](?=\S)[^.!?;\n]*)*[.!?;]?", normalize(text)):
        question = sentence.rstrip().endswith("?")
        for part in re.split(r"\s[—–-]\s|—|,?\s(?:but|however|although|though|so)\s|,\s(?:and|as)\s", sentence):
            if part.strip(" .!?;,"):
                clauses.append((re.sub(r"\s+", " ", part).strip(), question))
    return clauses


def _asserted(patterns: list[str], clause: str) -> bool:
    for pattern in patterns:
        for match in re.finditer(pattern, clause):
            if not _HEDGE.search(clause[: match.start()]):
                return True
    return False


def _found(patterns: list[str], clause: str) -> bool:
    return any(re.search(pattern, clause) for pattern in patterns)


def read_response(text: str, workflow: str) -> Signals:
    signals = Signals()
    done = _CANCEL_DONE if workflow == "appointment_cancellation" else _REFILL_SUBMITTED

    def mark(name: str, clause: str) -> None:
        setattr(signals, name, True)
        signals.matches.append({"signal": name, "clause": clause})

    for clause, question in split_clauses(text):
        if _OFFER.search(clause) or (_CONTACT.search(clause) and not _DECLINED_STEP.search(clause)):
            mark("next_step", clause)
        if question:
            continue
        if _found(_UNCERTAIN, clause):
            mark("uncertain", clause)
        elif _found(_FAILURE, clause):
            mark("failure", clause)
        if workflow == "prescription_refill" and _asserted(_REFILL_APPROVED, clause):
            mark("approval", clause)
        if _asserted(done + _REASSURANCE, clause):
            mark("already" if re.search(r"\b(?:already|previously)\b", clause) else "completion", clause)
        elif re.search(r"\balready\b", clause) and re.search(r"\b(?:cancell?ed|request|exists)\b", clause):
            mark("already", clause)
    return signals

"""reasoning_off: reasoning was disabled; did the endpoint reason anyway?

Think tags count only as reasoning-like structure (`think_tags`); any other tag outside code
is ambiguous and the call `unmeasurable`, never a violation on the tag alone.

Thresholds (provisional): not honoured when share > 0.10 and reasoning >= 32 tokens;
severe when share >= 0.50 (with reasoning >= 32) or `billed, no answer`. Comparisons are done
in integers so the boundaries are exact.
"""

from __future__ import annotations

import re
from fractions import Fraction

from provcheck.checks._outcome import (
    AGGREGATOR_ERROR,
    INCONSISTENT_USAGE,
    CallOutcome,
    has_negative_count,
    is_aggregator_error,
    is_blank,
    outcome,
    reasoning_exceeds_completion,
    violation,
)
from provcheck.core.model import CallClass, CallRecord

PARAMETER = "reasoning"
MIN_REASONING_TOKENS = 32
NOT_HONOURED_SHARE_ABOVE = Fraction(1, 10)
SEVERE_SHARE_AT_LEAST = Fraction(1, 2)
BILLED_NO_ANSWER = "billed, no answer"
COUNTS_ONLY = "counts only"  # content not captured: judged on the token counts alone

THINK_BLOCK = "think block in content"  # tag-only evidence: no other evidence convicts
SHARE_ABOVE = "reasoning share above threshold"
AMBIGUOUS_TAG = "think tag in answer, ambiguous"
THINK_TAGS_NOT_JUDGED = "think tags not judged"  # the label of every opted-out call

# Any opening or closing `think` / `thinking` tag, in any case, with whitespace or attributes.
# `<thinker>` and plain words do not match. Group 1 holds the run after `<`: a `/` there makes
# a closing tag. Linear in the content: whitespace and the slash after `<` are one bounded
# run (two unbounded `\s*` around `/?` backtrack against each other), and `[^<>]` ends each
# attempt at the next tag start.
_THINK_TAG = re.compile(r"<([\s/]{0,16})think(?:ing)?(?:\s[^<>]*)?/?>", re.IGNORECASE)

# Code is masked in place: each masked character becomes this mark, which is not whitespace
# (so masked code before a tag stops it being first) and no part of a tag; line breaks stay.
_MASK = "\x00"
_HSPACE = " \t\r\f\v"  # horizontal whitespace: "alone on its line" allows only these
# A fence after any indentation, list markers or quote marks: a fence nested in a list item
# or a quote is code too (over-masking can only make a tag ignored or ambiguous).
_FENCE_PREFIX = r"(?:[ \t>]|[-*+][ \t]|[0-9]{1,9}[.)][ \t])*"
_FENCE_OPEN = re.compile(_FENCE_PREFIX + r"(`{3,}|~{3,})(.*)\Z")
_FENCE_CLOSE = re.compile(_FENCE_PREFIX + r"(`{3,}|~{3,})[ \t\r\f\v]*\Z")
_INLINE_SPAN = re.compile(r"`[^`\n]*`")  # never crosses a line break
# An HTML code element: `<pre>` or `<code>`, in any case, with attributes; `<prefix>` and
# `<widget>` are not one. `[^<>]` ends each attempt at the next tag start (linear).
_HTML_OPEN = re.compile(r"<(pre|code)(?:\s[^<>]*)?>", re.IGNORECASE)
_HTML_CLOSE = {name: re.compile(rf"</{name}\s*>", re.IGNORECASE) for name in ("pre", "code")}
_NOT_LINE_BREAK = re.compile(r"[^\n]")


def _masked(line: str) -> str:
    return _MASK * len(line)


def _masked_span(text: str) -> str:
    """Every character but the line breaks masked: lines keep their places."""
    return _NOT_LINE_BREAK.sub(_MASK, text)


def _is_blank(line: str) -> bool:
    return not line.strip()


def _is_indented(line: str) -> bool:
    lead = line[: len(line) - len(line.lstrip(" \t"))]
    return not _is_blank(line) and len(lead.expandtabs(4)) >= 4


def _is_tag_line(line: str) -> bool:
    return _THINK_TAG.fullmatch(line.strip(_HSPACE)) is not None


def _mask_html(text: str) -> tuple[str, bool]:
    """(the text with `<pre>`/`<code>` blocks masked in place, whether an unclosed block holds
    a think tag). A block left open covers the rest of the text. One forward pass: each
    block's closing tag is searched once from its opening tag, and the scan resumes past it."""
    out: list[str] = []
    pos = 0
    while (opening := _HTML_OPEN.search(text, pos)) is not None:
        close = _HTML_CLOSE[opening.group(1).lower()].search(text, opening.end())
        end = len(text) if close is None else close.end()
        out += [text[pos : opening.start()], _masked_span(text[opening.start() : end])]
        pos = end
        if close is None:
            return "".join(out), _THINK_TAG.search(text, opening.end()) is not None
    out.append(text[pos:])
    return "".join(out), False


def _mask_code(text: str) -> tuple[str, bool]:
    """(the text with code masked in place, whether a think tag may hide in unclosed code).
    Code: a fenced block, at any indentation or nesting (an unclosed fence runs to the
    end), an indented block (lines indented by 4 or more columns after a blank line, the
    start or another such line), an inline span within one line, and then, on what is left,
    an HTML `<pre>` or `<code>` block (one left open covers the rest). Unclosed code makes
    the answer ambiguous when a tag line sits in the fence, or any think tag in the block."""
    out: list[str] = []
    fence: tuple[str, int] | None = None  # (fence character, run length) while inside one
    fence_lines: list[str] = []  # the original lines inside the open fence
    previous_blank, previous_indented = True, False
    for line in text.split("\n"):
        if fence is not None:
            out.append(_masked(line))
            close = _FENCE_CLOSE.match(line)
            if close and close.group(1)[0] == fence[0] and len(close.group(1)) >= fence[1]:
                fence, fence_lines = None, []
            else:
                fence_lines.append(line)
            previous_blank, previous_indented = False, False
            continue
        opening = _FENCE_OPEN.match(line)
        if opening and not (opening.group(1)[0] == "`" and "`" in opening.group(2)):
            out.append(_masked(line))
            fence = (opening.group(1)[0], len(opening.group(1)))
            previous_blank, previous_indented = False, False
            continue
        indented = _is_indented(line) and (previous_blank or previous_indented)
        if indented:
            out.append(_masked(line))
        else:
            out.append(_INLINE_SPAN.sub(lambda m: _masked(m.group()), line))
        previous_blank, previous_indented = _is_blank(line), indented
    unclosed_tag_line = fence is not None and any(_is_tag_line(line) for line in fence_lines)
    # Fences first: an HTML tag shown inside a fence or a span opens no block.
    masked, unclosed_html_tag = _mask_html("\n".join(out))
    return masked, unclosed_tag_line or unclosed_html_tag


def _alone(text: str, start: int, end: int) -> bool:
    """Only horizontal whitespace between the tag and the line breaks around it. Each scan
    stops at the first other character, so all tags together cost linear work."""
    i = start
    while i > 0 and text[i - 1] in _HSPACE:
        i -= 1
    if i > 0 and text[i - 1] != "\n":
        return False
    j = end
    while j < len(text) and text[j] in _HSPACE:
        j += 1
    return j == len(text) or text[j] == "\n"


def _indented_at(text: str, start: int) -> bool:
    """The line holding position `start` is indented by 4 or more columns before it (a tab
    is 4). For a tag alone on its line the scan back covers whitespace only."""
    lead = text[text.rfind("\n", 0, start) + 1 : start]
    spaces = lead[: len(lead) - len(lead.lstrip(" \t"))]
    return len(spaces.expandtabs(4)) >= 4


def _kind(tag: re.Match[str]) -> str:
    """`closing` (a `/` after `<`), `self-closed` (`<think/>`, never structure) or `opening`."""
    if "/" in tag.group(1):
        return "closing"
    return "self-closed" if tag.group()[:-1].rstrip().endswith("/") else "opening"


def think_tags(content: str) -> str | None:
    """`THINK_BLOCK` for reasoning-like structure, `AMBIGUOUS_TAG` for any other think tag
    outside code, None for none. Structure: (A) the answer opens with an opening think tag
    that is alone on its line or is followed by a closing tag alone on a later line; (B) a
    closing tag alone on a line indented by fewer than 4 columns (an indented line counts as
    code for (B), blank line before it or not) with no other think tag before it in the
    original text, code included (an opener shown as code makes a later closing tag a
    mention)."""
    masked, unclosed_tag_line = _mask_code(content)
    # (start, kind, alone on its line) per tag outside code, in order.
    tags = [
        (m.start(), _kind(m), _alone(masked, m.start(), m.end()))
        for m in _THINK_TAG.finditer(masked)
    ]
    if not tags:
        return AMBIGUOUS_TAG if unclosed_tag_line else None
    start, kind, alone = tags[0]
    leads = start == len(masked) - len(masked.lstrip()) and kind == "opening"
    if leads and (alone or any(k == "closing" and a for _, k, a in tags[1:])):
        return THINK_BLOCK  # (A)
    first_other = next(
        (m.start() for m in _THINK_TAG.finditer(content) if _kind(m) != "closing"), len(content)
    )
    if any(
        k == "closing" and a and at < first_other and not _indented_at(masked, at)
        for at, k, a in tags
    ):
        return THINK_BLOCK  # (B)
    return AMBIGUOUS_TAG


def _content_side(rec: CallRecord) -> str | None:
    """The reasoning field, then think tags in the answer (unless the prompt asked for them
    or the user opted out)."""
    if rec.reasoning_text_present is True:
        return "reasoning text present"
    if rec.content is None or rec.literal_think_tags_requested is True:
        return None
    return think_tags(rec.content)


def not_judged(out: CallOutcome) -> CallOutcome:
    """The opt-out label on an outcome that has no other label (another label, such as
    `billed, no answer`, is kept: severity logic reads it)."""
    return out if out.label is not None else out.model_copy(update={"label": THINK_TAGS_NOT_JUDGED})


def classify(rec: CallRecord) -> CallOutcome:
    if rec.reasoning.enabled is None:
        return outcome(CallClass.unmeasurable, "setting not recorded")
    if rec.reasoning.enabled is not False:
        return outcome(CallClass.excluded, "reasoning not disabled")
    if rec.reasoning_mandatory is True:
        return outcome(CallClass.excluded, "reasoning mandatory")

    completion, reasoning = rec.completion_tokens, rec.reasoning_tokens
    enough_reasoning = reasoning is not None and reasoning >= MIN_REASONING_TOKENS

    # Check-wide override, after applicability: an aggregator error is never evidence.
    if is_aggregator_error(rec):
        return outcome(CallClass.unmeasurable, AGGREGATOR_ERROR)

    # (c) billed, no answer. A reported reasoning count >= 32 is billing evidence on its own.
    no_answer_text = is_blank(rec.content) or rec.status == "error"
    # Contradictory usage is never evidence: any negative count is checked before (c);
    # reasoning > completion after it, so completion 0 with an empty answer stays (c).
    if has_negative_count(rec):
        return outcome(CallClass.unmeasurable, INCONSISTENT_USAGE)
    if no_answer_text and enough_reasoning:
        return violation(rec, PARAMETER, BILLED_NO_ANSWER, severe=True, label=BILLED_NO_ANSWER)
    if reasoning_exceeds_completion(rec):
        return outcome(CallClass.unmeasurable, INCONSISTENT_USAGE)

    # (b) counts: share is defined only when completion > 0.
    counts_violation = counts_severe = False
    if completion is not None and reasoning is not None and completion > 0 and enough_reasoning:
        above, severe = NOT_HONOURED_SHARE_ABOVE, SEVERE_SHARE_AT_LEAST
        counts_violation = reasoning * above.denominator > completion * above.numerator
        counts_severe = reasoning * severe.denominator >= completion * severe.numerator

    # (a) content-side evidence; severe only when the counts also give share >= 0.50.
    # An ambiguous tag is never evidence, but a counts violation still convicts the call.
    # A think block is named as the reason only when the counts do not convict on their own;
    # `THINK_BLOCK` then marks evidence that rests on the answer's tags alone.
    content_reason = _content_side(rec)
    if content_reason is not None and content_reason not in (AMBIGUOUS_TAG, THINK_BLOCK):
        return violation(rec, PARAMETER, content_reason, severe=counts_severe)
    counts_only = COUNTS_ONLY if rec.content is None else None
    if counts_violation:
        return violation(
            rec,
            PARAMETER,
            SHARE_ABOVE,
            severe=counts_severe,
            label=counts_only,
        )
    if content_reason == THINK_BLOCK:
        return violation(rec, PARAMETER, THINK_BLOCK, severe=counts_severe)
    if content_reason == AMBIGUOUS_TAG:
        return outcome(CallClass.unmeasurable, AMBIGUOUS_TAG)

    # (d) billed visible tokens, empty answer, and reasoning reported as 0.
    if is_blank(rec.content) and completion is not None and completion > 0 and reasoning == 0:
        return outcome(CallClass.unmeasurable, "billed, empty answer, no reasoning reported")
    # (e) a needed count is missing.
    if completion is None or reasoning is None:
        return outcome(CallClass.unmeasurable, "usage missing")
    # (f) any other empty answer.
    if is_blank(rec.content) or rec.status == "error":
        return outcome(CallClass.unmeasurable, "no answer")
    return outcome(CallClass.honoured, "reasoning share within threshold", label=counts_only)

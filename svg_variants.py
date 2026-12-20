"""Ask Claude Haiku 5.5 for three SVG variations of a concept and save them as files.

Usage:
    python svg_variants.py "lighthouse"
    python svg_variants.py            # prompts for the concept

The web UI (server.py) imports generate_variants() and save_variants() from here.
"""

import re
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import anthropic
from dotenv import load_dotenv

load_dotenv()

MODEL = "claude-haiku-5-5"
MAX_TOKENS = 8000

# Claude Haiku 5.5 list prices in USD per million tokens (prompts up to 100K tokens).
INPUT_PRICE_PER_MTOK = 0.10
OUTPUT_PRICE_PER_MTOK = 0.50

OUTPUT_DIR = Path(__file__).parent / "output"
SVG_NAMESPACE = "{http://www.w3.org/2000/svg}"

SYSTEM_PROMPT = (
    "You are an SVG illustrator. You produce simple, valid SVG 1.1 markup "
    "that renders correctly on its own."
)

USER_PROMPT = """Concept: "{concept}"

Create exactly 3 different SVG illustrations of this concept. Each one must be a distinct visual interpretation: vary the composition, the metaphor or the color palette. Do not make three minor variations of the same drawing.

Rules for every SVG:
- Root element: <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 200" width="200" height="200">
- Use only these elements: svg, g, rect, circle, ellipse, line, polyline, polygon, path.
- Do not use text, image, script, style, foreignObject, animate, set, use, filters or any external reference.
- Use at most 40 elements per SVG.
- Use flat fill colors written as hex values (for example #2a9d8f).
- Make each SVG self-contained.

Output format: return exactly three fenced code blocks tagged `svg`, in order (1, 2, 3). Put no other text before, between or after them."""

SVG_BLOCK_RE = re.compile(r"```svg\s*\n(.*?)```", re.DOTALL)
# Markup the server refuses even if it is well-formed XML.
FORBIDDEN_RE = re.compile(r"<script\b|<foreignObject\b|\son[a-zA-Z]+\s*=", re.IGNORECASE)


class GenerationError(Exception):
    """Haiku's output could not be used."""


class NoSvgReply(GenerationError):
    """Haiku replied in prose without any SVG blocks (often a soft refusal). Carries its text and usage."""

    def __init__(self, text, usage):
        self.text = text.strip()
        self.usage = usage
        super().__init__("Claude replied without SVG code.")


class RefusalError(GenerationError):
    """Haiku declined the request. Carries the refusal details and the usage spent on it."""

    def __init__(self, category, explanation, usage):
        self.category = category
        self.explanation = explanation
        self.usage = usage
        super().__init__("Haiku declined this request.")


@dataclass
class Usage:
    requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    def add(self, response):
        self.requests += 1
        self.input_tokens += response.usage.input_tokens
        self.output_tokens += response.usage.output_tokens

    @property
    def total_tokens(self):
        return self.input_tokens + self.output_tokens

    @property
    def cost_usd(self):
        return (
            self.input_tokens * INPUT_PRICE_PER_MTOK
            + self.output_tokens * OUTPUT_PRICE_PER_MTOK
        ) / 1_000_000

    def to_dict(self):
        return {
            "requests": self.requests,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "cost_usd": round(self.cost_usd, 8),
        }


def ask(client, messages, usage):
    """Send the conversation to Haiku, record its usage and return the response."""
    response = client.messages.create(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        system=SYSTEM_PROMPT,
        messages=messages,
    )
    usage.add(response)
    if response.stop_reason == "max_tokens":
        raise GenerationError("Haiku's response was cut off at max_tokens.")
    if response.stop_reason == "refusal":
        # stop_details is populated only for refusals; read it defensively.
        details = getattr(response, "stop_details", None)
        raise RefusalError(
            category=getattr(details, "category", None),
            explanation=getattr(details, "explanation", None),
            usage=usage,
        )
    return response


def response_text(response):
    return "".join(block.text for block in response.content if block.type == "text")


def validate(text):
    """Return (svg_blocks, problems). The response is usable when problems is empty."""
    blocks = [block.strip() for block in SVG_BLOCK_RE.findall(text)]
    problems = []

    if len(blocks) != 3:
        problems.append(f"found {len(blocks)} svg code blocks, expected exactly 3")

    for number, svg in enumerate(blocks, start=1):
        if FORBIDDEN_RE.search(svg):
            problems.append(f"block {number} contains forbidden markup (script, foreignObject or an on* attribute)")
            continue
        try:
            root = ET.fromstring(svg)
        except ET.ParseError as error:
            problems.append(f"block {number} is not well-formed XML: {error}")
            continue
        if root.tag != f"{SVG_NAMESPACE}svg":
            problems.append(f"block {number} root element is not <svg>")

    return blocks, problems


def generate_variants(concept):
    """Return (svg_strings, Usage) for the concept. Raises GenerationError or Anthropic errors."""
    client = anthropic.Anthropic()
    usage = Usage()
    messages = [{"role": "user", "content": USER_PROMPT.format(concept=concept)}]

    response = ask(client, messages, usage)
    text = response_text(response)
    blocks, problems = validate(text)

    if not blocks:
        # A prose reply is usually a soft refusal. Asking for a repair would only
        # repeat the request, so report the reply instead.
        raise NoSvgReply(text, usage)

    if problems:
        # Keep the failed turn (content blocks as returned) and ask for a fix.
        messages.append({"role": "assistant", "content": response.content})
        messages.append({
            "role": "user",
            "content": (
                "Your previous response had these problems:\n"
                + "\n".join(f"- {problem}" for problem in problems)
                + "\n\nReturn all three SVGs again in the required format."
            ),
        })
        response = ask(client, messages, usage)
        text = response_text(response)
        blocks, problems = validate(text)
        if not blocks:
            raise NoSvgReply(text, usage)
        if problems:
            raise GenerationError(
                "Haiku's corrected response is still invalid:\n- " + "\n- ".join(problems)
            )

    return blocks, usage


def slugify(text):
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug or "concept"


def save_variants(concept, blocks):
    """Write the SVGs to output/ and return their paths."""
    OUTPUT_DIR.mkdir(exist_ok=True)
    slug = slugify(concept)
    paths = []
    for number, svg in enumerate(blocks, start=1):
        path = OUTPUT_DIR / f"{slug}_{number}.svg"
        path.write_text(svg + "\n", encoding="utf-8")
        paths.append(path)
    return paths


def main():
    concept = " ".join(sys.argv[1:]).strip() or input("Concept: ").strip()
    if not concept:
        sys.exit("No concept given.")

    try:
        blocks, usage = generate_variants(concept)
    except anthropic.AuthenticationError:
        sys.exit("Authentication failed. Check ANTHROPIC_API_KEY in your .env file.")
    except anthropic.APIConnectionError:
        sys.exit("Could not reach the Anthropic API. Check your network connection.")
    except anthropic.APIStatusError as error:
        sys.exit(f"Anthropic API error (HTTP {error.status_code}): {error.message}")
    except RefusalError as error:
        detail = f" Category: {error.category}." if error.category else ""
        detail += f" {error.explanation}" if error.explanation else ""
        sys.exit(f"{error}{detail}")
    except NoSvgReply as error:
        sys.exit(f"{error}\n\n{error.text}")
    except GenerationError as error:
        sys.exit(str(error))

    for path in save_variants(concept, blocks):
        print(path)
    print(
        f"Tokens: {usage.input_tokens} input, {usage.output_tokens} output, "
        f"{usage.total_tokens} total | Cost: ${usage.cost_usd:.6f} USD"
    )


if __name__ == "__main__":
    main()

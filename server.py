"""Local web UI for svg_variants.

Run from the project folder:
    .venv/bin/uvicorn server:app --reload --host 127.0.0.1 --port 8000

Then open http://127.0.0.1:8000
"""

from pathlib import Path

import anthropic
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from svg_variants import GenerationError, NoSvgReply, RefusalError, generate_variants, save_variants

STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(title="SVG Variants")


class VariantsRequest(BaseModel):
    concept: str = Field(min_length=1, max_length=200)


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.post("/api/variants")
def variants(request: VariantsRequest):
    concept = request.concept.strip()
    if not concept:
        raise HTTPException(status_code=400, detail="Concept is empty.")

    try:
        svgs, usage = generate_variants(concept)
    except anthropic.AuthenticationError:
        raise HTTPException(status_code=500, detail="Authentication failed. Check ANTHROPIC_API_KEY in your .env file.")
    except anthropic.APIConnectionError:
        raise HTTPException(status_code=502, detail="Could not reach the Anthropic API.")
    except anthropic.APIStatusError as error:
        raise HTTPException(status_code=502, detail=f"Anthropic API error (HTTP {error.status_code}): {error.message}")
    except RefusalError as error:
        # Structured detail so the page can show the refusal category and explanation.
        raise HTTPException(
            status_code=422,
            detail={
                "type": "refusal",
                "message": str(error),
                "category": error.category,
                "explanation": error.explanation,
                "usage": error.usage.to_dict(),
            },
        )
    except NoSvgReply as error:
        # Claude's own prose reply, shown as-is so the user sees why there are no SVGs.
        raise HTTPException(
            status_code=422,
            detail={
                "type": "no_svg",
                "heading": "Claude replied without SVG code",
                "message": error.text,
                "usage": error.usage.to_dict(),
            },
        )
    except GenerationError as error:
        raise HTTPException(status_code=422, detail=str(error))

    paths = save_variants(concept, svgs)
    return {
        "variants": svgs,
        "files": [path.name for path in paths],
        "usage": usage.to_dict(),
    }

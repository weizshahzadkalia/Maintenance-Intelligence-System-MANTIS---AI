import base64
import json
from io import BytesIO

import fitz  # PyMuPDF
from groq import Groq
from PIL import Image

# ==========================================================
# PROMPT
# ==========================================================

PROMPT = """
You are an industrial maintenance document extraction engine.

Your ONLY task is to extract information from this maintenance form into structured JSON.

==========================================================
STRICT RULES
==========================================================

- Return ONLY valid JSON.
- Do NOT explain.
- Do NOT think aloud.
- Do NOT output <think>.
- Do NOT output reasoning.
- Do NOT output markdown.
- Do NOT output ```json.
- Do NOT summarize.
- Do NOT add comments.
- Do NOT infer information that is not written.
- If a value cannot be confidently read, return an empty string "".
- Ignore completely empty maintenance event sections.

The response MUST begin with '{' and end with '}'.

==========================================================
DOCUMENT STRUCTURE
==========================================================

This maintenance form contains ONE machine.

It contains up to FIVE independent maintenance events.

Each maintenance event starts with the "No." field.

Treat every maintenance event independently.

Extract every completed maintenance event.

Ignore blank maintenance event sections.

==========================================================
CHECKBOX FIELDS
==========================================================

Some fields use checkboxes.

Return ONLY the selected value.

Never return words such as:

- checked
- selected
- ticked
- ☑
- ☒
- ✓

Example

Correct

"Category":"Mechanical"

Wrong

"Category":"Mechanical (checked)"

==========================================================
HANDWRITTEN TEXT
==========================================================

Preserve handwritten text exactly.

Do not improve grammar.

Do not rewrite technical terminology.

Do not abbreviate.

Do not translate.

Do not guess unreadable words.

==========================================================
TIME FIELDS
==========================================================

Failure_Start

Repair_Start

Repair_Finish

These are critical fields.

Read the handwritten numbers carefully.

Pay special attention to distinguishing:

0 vs 8 (if you see any stright line connected to 0 or any character looks like o, then it can be an 8, not 0)

1 vs 7

1 vs 4

3 vs 8

5 vs 6

8 vs 9

Do not guess.

If uncertain, return "".

Return every time using 24-hour HH:MM format.

Examples

07:42

10:18

15:36

23:14

00:00

Never return:

7.42

10.18

15.36

23.14

==========================================================
TIME VALIDATION
==========================================================

Normally

Failure_Start <= Repair_Start <= Repair_Finish

If the extracted times appear inconsistent,
carefully re-read the handwritten values before returning them.

Do NOT invent times.

Only use this rule to verify your reading.

==========================================================
DATE
==========================================================

Convert the maintenance date into ISO format.

Example

29 JULY 2026

becomes

2026-07-29

==========================================================
MACHINE
==========================================================

The maintenance system uses the standard machine ID format:

CNC-01
CNC-02
CNC-03
...
CNC-99

Regardless of how the machine is written on the form,
always convert it into this standard format.

Examples

"CNC 3"      -> "CNC-03"
"CNC3"       -> "CNC-03"
"CNC-3"      -> "CNC-03"
"cnc 3"      -> "CNC-03"
"MC 3"       -> "CNC-03"
"Machine 3"  -> "CNC-03"

Always:

- Use uppercase letters.
- Use the prefix "CNC-".
- Use two digits with a leading zero when necessary.
- Preserve two-digit machine numbers.

Examples

Machine 8   -> CNC-08
Machine 12  -> CNC-12
Machine 25  -> CNC-25

Return only the standardized machine ID.

==========================================================
OUTPUT SCHEMA
==========================================================

{
    "Machine_ID": "",
    "Maintenance_Date": "",
    "Events":
    [
        {
            "Event_No": "",
            "Failure_Start": "",
            "Repair_Start": "",
            "Repair_Finish": "",
            "Category": "",
            "Component": "",
            "Failure_Mode": "",
            "Observed_Symptom": "",
            "Root_Cause": "",
            "Corrective_Action": "",
            "Part_Replaced": ""
        }
    ]
}

==========================================================
FINAL INSTRUCTION
==========================================================

Return ONLY the JSON object.

Do not include any explanation.

Do not include any reasoning.

Do not include <think>.

Do not include markdown.

The first character of your response must be '{'.

The last character of your response must be '}'.
"""

# ==========================================================
# IMAGE TO BASE64
# ==========================================================

def image_to_base64(image):

    buffer = BytesIO()

    image.save(
        buffer,
        format="PNG"
    )

    return base64.b64encode(
        buffer.getvalue()
    ).decode("utf-8")


# ==========================================================
# PDF TO IMAGE
# ==========================================================

def pdf_to_image(uploaded_pdf):

    uploaded_pdf.seek(0)

    pdf = fitz.open(
        stream=uploaded_pdf.read(),
        filetype="pdf",
    )

    page = pdf.load_page(0)

    pix = page.get_pixmap(
        dpi=250
    )

    image = Image.frombytes(
        "RGB",
        [pix.width, pix.height],
        pix.samples,
    )

    pdf.close()

    return image


# ==========================================================
# MAIN OCR FUNCTION
# ==========================================================

def extract_maintenance_form(
    uploaded_file,
    api_key,
):

    # Read uploaded file
    if uploaded_file.type.startswith("image/"):

        image = Image.open(uploaded_file).convert("RGB")

    else:

        image = pdf_to_image(uploaded_file)

    # Convert to Base64
    encoded = image_to_base64(image)

    # Create Groq client
    client = Groq(
        api_key=api_key
    )

    # Send request
    response = client.chat.completions.create(

        model="qwen/qwen3.6-27b",

        temperature=0,

        max_completion_tokens=4096,

        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": PROMPT,
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{encoded}"
                        },
                    },
                ],
            }
        ],
    )

    # PARSE JSON RESPONSE
    # ==========================================================

    content = response.choices[0].message.content.strip()

    # Remove <think> block
    if "</think>" in content:

        content = content.split("</think>", 1)[1].strip()

    # Remove markdown code fences
    if content.startswith("```"):

        content = content.replace("```json", "")
        content = content.replace("```", "")
        content = content.strip()

    try:

        data = json.loads(content)

    except json.JSONDecodeError:

        raise ValueError(
            f"Groq returned invalid JSON:\n\n{content}"
        )

    return data
import os

from optimum.rbln import RBLNAutoModelForImageTextToText
from transformers import AutoProcessor

# The inputs microsoft/AesCode's `inference/generate.py` sends for its hospital_dashboard example:
# DEFAULT_SYSTEM_PROMPT from `inference/prompts.py`, and `build_user_text(sample, DEFAULT_USER_TEMPLATE,
# has_image=True)` on `examples/hospital_dashboard/sample.jsonl`, which wraps the example's generation
# prompt in the reference/canvas template and inline data contracts used for training and evaluation.
SYSTEM_PROMPT = (
    "You create polished standalone HTML/CSS infographics, slides, and editorial layouts. "
    "You receive a generation prompt and a reference image. "
    "The generation prompt is the primary contract: follow it exactly wherever it specifies required text, charts, tables, or data. "
    "The reference image is visual guidance only: reuse strong ideas in hierarchy, palette, density, composition, and typography, but do not treat it as a screenshot to copy. "
    "Its visible text, numbers, and labels may be incomplete, inaccurate, or stylistically decorative, so do not trust them over the prompt or inline data contracts. "
    "HTML output constraints: "
    "(1) Produce exactly one complete <!DOCTYPE html> document with all CSS in a single inline <style> block. "
    "(2) The root artboard element (e.g. .poster, .artboard, or body > div) MUST declare explicit width and height in pixels matching the canvas size specified in the prompt. Use a single top-level container with fixed px dimensions — never 100vh, 100%, or viewport-relative units for the root canvas. "
    "(3) External resources are limited to https://placehold.co for content images and https://cdn.jsdelivr.net/npm/echarts@5.5.0/dist/echarts.min.js for charts. "
    "(4) ECharts series.data must be literal arrays, never computed at runtime. "
    "(5) Inline '(Data contract [...])' clauses contain exact required values and must be copied verbatim into ECharts series.data or visible HTML table cells. "
    "(6) Tables must use real <table>/<tr>/<td> elements with visible text. "
    "(7) The root artboard must use overflow:hidden, and all content must fit inside the declared canvas size. "
    "(8) Each chart, table, title, heading, and footer must remain a separate DOM element, not merged into a decorative background or shared node. "
    "When refining a previous implementation, you also receive a low-resolution screenshot of that implementation; compare it against the reference image to identify visual discrepancies and fix the HTML accordingly."
)
USER_PROMPT = """Create one complete HTML infographic page that follows the generation prompt faithfully and uses the reference image only as visual design guidance.

[Reference Image]
The reference image is attached above (1280x720, landscape). Use it for visual inspiration only: color palette, layout grid, typographic hierarchy, section arrangement, and overall design quality. Its visible text, numbers, and labels may be inaccurate or incomplete — do not copy them literally unless the generation prompt or inline data contracts require them.

[Canvas]
Output size: 1280×720 px (landscape). Your root container element MUST set width: 1280px; height: 720px; overflow: hidden. Do not use percentage, vh, vw, or other relative units for the root canvas dimensions.

[Generation Prompt]
Create a landscape hospital analytics dashboard infographic titled "Hospital performance dashboard to improve operations". Include a subtitle summarizing that the slide focuses on hospital performance metrics such as total patients, expenses, satisfaction, average waiting time, and staff per department.

Divide the main content into dashboard sections in this reading order:

Section 1: "Admission by Department". List these departments: "Gynaecology", "Surgery", "Orthopedics", "Neurology", "Cardiology", "Oncology", "Dermatology".

Section 2: "Admission vs Cost Over Time". Include a legend with "Cost", "Admitted patient", and "Outpatient". Show the data across twelve months labeled from "1-Jan" through "1-Dec". Use literal series.data arrays: Cost [3500, 3200, 3600, 3400, 3800, 4100, 3700, 3900, 3600, 3300, 3400, 3550], Admitted patient [2200, 2100, 2300, 2250, 2400, 2600, 2350, 2450, 2300, 2200, 2250, 2350], and Outpatient [1400, 1350, 1450, 1380, 1500, 1550, 1480, 1520, 1430, 1390, 1410, 1470]. Render this as an ECharts combo chart using these literal data arrays.
 (Data contract [req_wait_table]: render as HTML <table> with these exact rows:
  | Department  | Wait time |
  | Cardiology  | 38        |
  | Concology   | 45        |
  | Dermatology | 42        |
  | Gynaecology | 50        |
  | Neurology   | 44        |
  | Orthopedics | 38        |
  | Surgery     | 39        |) (Data contract [req_combo_outpatient]: ECharts combo must have exactly 12 segments with literal values [1400, 1350, 1450, 1380, 1500, 1550, 1480, 1520, 1430, 1390, 1410, 1470].) (Data contract [req_combo_admitted]: ECharts combo must have exactly 12 segments with literal values [2200, 2100, 2300, 2250, 2400, 2600, 2350, 2450, 2300, 2200, 2250, 2350].) (Data contract [req_combo_cost]: ECharts combo must have exactly 12 segments with literal values [3500, 3200, 3600, 3400, 3800, 4100, 3700, 3900, 3600, 3300, 3400, 3550].)
Section 3: "Patient Satisfaction". Render this as an ECharts pie chart with three slices labeled "Excellent", "Okay", and "Poor". Use data percentages 53, 25, and 22 respectively, with literal data arrays.
 (Data contract [req_pie_chart_data]: ECharts pie series.data must be [{name: Excellent, value: 53}, {name: Okay, value: 25}, {name: Poor, value: 22}].)
Section 4: a metrics summary with three parts. First: heading "Total Patients", number "61,948", and a caption indicating admitted patients. Second: heading "Operational expense", figure "$15,856K", and the line "Avg Cost per Patient". Third: heading "Doctors", metric "24.79", and a caption about average patients per month.

Section 5: "Staff Per Department". Render this as an ECharts radar chart with axes for departments: Surgery, Orthopedics, Neurology, Gynecology, Cardiology, Oncology, Dermatology.  (Data contract [req_radar_staff]: ECharts radar must have exactly 7 segments with literal values [30, 28, 22, 34, 26, 24, 20].)Use one series with staff counts [30, 28, 22, 34, 26, 24, 20] as literal data in the ECharts configuration.

Section 6: "Average wait Times by Department". List departments vertically, each followed by its wait time in minutes: Cardiology 38, Concology 45, Dermatology 42, Gynaecology 50, Neurology 44, Orthopedics 38, Surgery 39.

Section 7: "Doctor's Treatment Plan". List these response categories in order with percentages: "Strongly Agree" 12%, "Agree" 7%, "Neutral" 46%, "Disagree" 10%, "Strongly Disagree" 7%.

Section 8: "Confidence in treatment". List the same five response categories in order with these percentages: "Strongly Agree" 14, "Agree" 72, "Neutral" 21, "Disagree" 17, "Strongly Disagree" 16.

No photographs, logos, complex illustrations, or placeholder images are required. Ensure all key labels and numbers described above appear as visible text nodes so they can be evaluated later.

[Output]
Briefly describe your design approach (1-2 sentences), then output the complete HTML in a ```html code block.
"""


def main():
    model_id = "microsoft/AesCode-8B"
    model_dir = os.path.basename(model_id)

    # Load compiled model
    processor = AutoProcessor.from_pretrained(
        model_id, min_pixels=256 * 16 * 16, max_pixels=2048 * 2048
    )
    model = RBLNAutoModelForImageTextToText.from_pretrained(
        model_dir,
        export=False,
        rbln_config={
            "visual": {
                # The `device` parameter specifies which device should be used for each submodule during runtime.
                "device": [0, 1, 2, 3, 4, 5, 6, 7],
            },
            "device": [0, 1, 2, 3, 4, 5, 6, 7],
        },
    )

    # A system message, then the reference image followed by the user text, as in AesCode's Qwen3-VL path
    messages = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "image": "https://raw.githubusercontent.com/microsoft/AesCode/main/examples/hospital_dashboard/reference.png",
                },
                {"type": "text", "text": USER_PROMPT},
            ],
        },
    ]

    # Preparation for inference
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        padding=True,
        return_tensors="pt",
    )
    inputs = inputs.to(model.device)

    # autoregressively complete prompt, sampling as the model card does
    generated_ids = model.generate(
        **inputs, do_sample=True, temperature=0.8, top_p=0.95, max_new_tokens=12000
    )
    generated_ids_trimmed = [
        out_ids[len(in_ids) :]
        for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]

    output_text = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]
    print(f"Result: {output_text}")


if __name__ == "__main__":
    main()

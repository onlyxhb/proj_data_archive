"""Independent product shots: references define appearance, not frame zero."""
import re

PRODUCT_PROMPT_VERSION = 'product-reference-opening-v2'


def normalize_product_prompt(text: str) -> str:
    # The LLM sometimes emits the presenter task tag even with correct prose.
    return re.sub(r'\[[^\]\n]*keyframe completion[^\]\n]*\]',
                  '[reference generation + audio reuse]', text, flags=re.I)


def product_fallback(action: str) -> str:
    return (
        'subject_definitions:\n<Picture 1> is the scene, background and lighting where this shot happens. '
        '<Subject 1> is the product in <Picture 2>, preserving its shape, '
        'materials, colors and design. Each requested unit is the same product. '
        '<Audio 1> is background narration without a visible speaker.\n\n'
        'summary:\n[reference generation + audio reuse] A fully independent product-advertisement shot. '
        'The requested arrangement and framing are already present from the first visible frame.\n\n'
        'retention_analysis:\n<Picture 1>: partially_preserved - preserve the scene, background and lighting style; '
        'recompose quantity, placement and framing according to this shot. '
        '<Picture 2>: fully_preserved - preserve the product appearance and design. '
        "<Subject 1>: fully_preserved. <Audio 1>: fully_copy.\n\n"
        'detailed_description:\n[Shot 1] ' + action + ' The stated opening product count and placement '
        'are present immediately. Quantities change only through the explicitly described placement '
        'or removal action. Show hands when requested, without adding a presenter, face or body; '
        'no relay handoff is required.\n\n'
        'overall_soundscape:\nReuse <Audio 1> continuously as background narration.\n\n'
        'non_diegetic_music:\nNone'
    )

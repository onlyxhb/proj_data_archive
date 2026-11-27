"""Per-template direction for replacing every shot, with actual image inspection."""
import json
import threading
from pathlib import Path

from .config import read_resource_text

PROMPTS_PATH = Path(__file__).resolve().parents[1] / "resources/prompts/same_style_direction.json"
_LOCK = threading.Lock()
_PROMPTS: dict | None = None


def _prompts() -> dict:
    global _PROMPTS
    with _LOCK:
        if _PROMPTS is None:
            _PROMPTS = json.loads(read_resource_text(PROMPTS_PATH))
        return _PROMPTS

def rewrite_brief(template, config, refs):
    fields = {k: config.get(k, '') for k in ('subject', 'product', 'background', 'text')}
    defaults = template.get('defaults', {})
    edits = {k: v for k, v in fields.items() if v.strip() and v != defaults.get(k)}
    roles = [{'picture': i, 'role': role} for i, (role, _) in enumerate(refs, 1)]
    prompts = _prompts()
    guides = prompts["guides"]
    system = prompts["system"]
    user = json.dumps(dict(template_style=guides[template['id']] if template['id'] in guides else template['direction_guide'], template_prompt=template['prompt_zh'],
                           defaults=defaults, explicit_fields=edits, actual_images=roles,
                           request=config.get('change_request', '') or prompts["default_request"], visible_text=fields['text'], final_constraints={k: ('以对应上传图片为准，结合explicit_fields中的补充' if {'subject':'character','product':'product','background':'background'}.get(k) in {role for role,_ in refs} else fields[k] or defaults.get(k,'')) for k in ('subject','product','background')}), ensure_ascii=False)
    return system, user

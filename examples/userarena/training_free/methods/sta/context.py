"""Native STA and OPTD prompt, candidate and history construction."""
from __future__ import annotations

import json
import re
from typing import List

from recagent import feed_geometry, ipv_geometry
from simulator.data import recent_history


IMAGE_TOKEN_COST = 1280


RESPONSE_RESERVE = 512


def _action_space_block() -> str:
    """Action-space contract with pixel-valued distances on both screens."""
    return """# 动作空间
动作用 JSON 表示。信息流页面与商品详情页各有一组可用动作，具体可用项由当前观测给出。

## 信息流页面
- 向下滑动：{{"type": "scroll_down", "distance": <{low}-{high}>}}
- 向上滑动：{{"type": "scroll_up", "distance": <{low}-{high}>}}
- 点击商品：{{"type": "click", "target": "商品标题"}}
- 结束浏览：{{"type": "end"}}

滑动的 distance 是像素值，信息流取值 {low}-{high}。

## 商品详情页
- 向下浏览：{{"type": "ipv_scroll_down", "distance": <{ipv_low}-{ipv_high}>}}
- 向上回看：{{"type": "ipv_scroll_up", "distance": <{ipv_low}-{ipv_high}>}}
- 滑动主图：{{"type": "ipv_swipe_pic"}}
- 点开主图：{{"type": "ipv_click_pic"}}
- 放大主图：{{"type": "ipv_zoom_pic"}}
- 查看商品参数：{{"type": "ipv_click_param"}}
- 进入评价列表：{{"type": "ipv_enter_comment"}}
- 查看一条评价：{{"type": "ipv_click_comment", "target": "C1"}}
- 加入购物车：{{"type": "ipv_cart"}}
- 立即购买：{{"type": "ipv_buy"}}
- 返回信息流：{{"type": "back_home"}}
- 结束浏览：{{"type": "end"}}

详情页的 distance 也是像素值，取值 {ipv_low}-{ipv_high}，一次最多一屏。""".format(
        low=feed_geometry.MIN_SCROLL_DISTANCE,
        high=feed_geometry.MAX_SCROLL_DISTANCE,
        ipv_low=ipv_geometry.MIN_SCROLL_DISTANCE,
        ipv_high=ipv_geometry.VIEWPORT_HEIGHT,
    )


OUTPUT_FORMAT_BLOCK = """# 输出格式
先给出第一人称的行为动机，再给出动作，严格输出一个 JSON 对象：
{
  "rationale": "<第一人称的一句话动机>",
  "action": { "type": "<动作类型>", ... }
}

<重要>
只输出一个 JSON 对象，不要输出任何其他内容。
</重要>"""


def build_system_prompt(has_current_image: bool) -> str:
    """System prompt, worded to match the current image actually supplied."""
    if has_current_image:
        context = (
            "# 观测\n"
            "当前观测包含该页面的**截图**和对应的**文字描述**。文字描述列出了当前屏幕内"
            "可见的内容。请结合截图与文字判断页面状态。"
        )
    else:
        context = (
            "# 观测\n"
            "当前观测是该页面的**文字描述**，列出了当前屏幕内可见的内容。"
        )

    screenshot_note = ""
    if has_current_image:
        screenshot_note = (
            "\n# 截图\n"
            "你会收到当前页面的截图，历史步骤仅以文字给出。\n"
        )

    return """<重要>
你要扮演一位正在手机淘宝上浏览商品的真实用户。系统会给出你的画像、此前的操作，
以及当前页面的观测。请预测你接下来的下一个动作，并给出这么做的动机。
</重要>

{action_space}

{context}
{screenshot}
{output_format}""".format(
        action_space=_action_space_block(),
        context=context,
        screenshot=screenshot_note,
        output_format=OUTPUT_FORMAT_BLOCK,
    )


def count_tokens(text: str, tokenizer=None) -> int:
    """Token count, exact when a tokenizer is available and estimated otherwise.

    The fallback assumes roughly 1.6 tokens per character, which suits mixed
    Chinese and JSON text and errs toward overestimating.
    """
    if tokenizer is not None:
        return len(tokenizer.encode(text, add_special_tokens=False))
    return int(len(text) * 1.6)


def build_action_candidates(record: dict) -> List[dict]:
    """Expand the current action mask into copyable JSON action candidates."""
    screen_type = record["screen_type"]
    viewport = record.get("scroll_viewport_height")
    if screen_type == "feed":
        maximum = feed_geometry.MAX_SCROLL_DISTANCE
    else:
        maximum = int(viewport or ipv_geometry.VIEWPORT_HEIGHT)
    distance = "{}-{} 的整数像素".format(
        feed_geometry.MIN_SCROLL_DISTANCE
        if screen_type == "feed" else ipv_geometry.MIN_SCROLL_DISTANCE,
        maximum,
    )

    candidates = []
    for action in record["available_actions"]:
        if action == "click":
            candidates.extend(
                {"type": action, "target": title}
                for title in record.get("click_targets") or ()
            )
        elif action == "ipv_click_comment":
            candidates.extend(
                {"type": action, "target": alias}
                for alias in record.get("comment_aliases") or ()
            )
        elif action in ("scroll_down", "scroll_up", "ipv_scroll_down", "ipv_scroll_up"):
            candidates.append({"type": action, "distance": distance})
        else:
            candidates.append({"type": action})
    return candidates


PROFILE_ITEMS = 20


def history_titles(items):
    """Take the latest 20 first, then collapse only adjacent equal products."""
    retained = []
    previous = None
    for item in recent_history(items or [], PROFILE_ITEMS):
        title = str(item.get('item_title') or item.get('title') or '').strip()
        key = str(item.get('item_id') or title).strip()
        if key and key == previous:
            retained[-1] = title
        else:
            retained.append(title)
        previous = key
    return [title for title in retained if title]


def profile_block(raw):
    info = raw.get('user_info') or {}
    fields = [f'{label}{info[key]}' for key, label in (('age', '年龄'), ('gender', '性别'), ('city', '城市'))
              if info.get(key)]
    lines = ['# 用户画像', '，'.join(fields) or '画像未知']
    for key, label in (('user_buy_list', '历史购买列表'), ('user_click_list', '历史点击列表')):
        titles = history_titles(raw.get(key))
        lines.append(f'# {label}（最近至多 {PROFILE_ITEMS} 条，合并连续重复商品）\n' +
                     ('\n'.join('- ' + title for title in titles) or '无'))
    return '\n'.join(lines)


def validate_history_limits(history_actions, history_images):
    for value in ((history_images,) if history_actions is None else (history_actions, history_images)):
        if type(value) is not int or value < 0:
            raise ValueError("history limits must be non-negative integers")


def system_prompt():
    return build_system_prompt(True).replace(
        '你会收到当前页面的截图，历史步骤仅以文字给出。',
        '你会收到当前页面的截图；历史步骤以文字给出，其中部分步骤可能附操作之前的页面截图。'
        '最后一张截图是当前页面。请按步骤结合截图、文字和已发生的动作判断当前状态。')


def build_prompt(profile, history, observation, candidates, current_image, *, cutoff_len=32768,
                 response='', tokenizer=None, history_actions=None, history_images=0, allow_missing_images=False,
                 system_instruction=None, describe_missing_image=True):
    """Oldest-to-newest history, then current image; discard whole old pairs."""
    validate_history_limits(history_actions, history_images)
    def text(value):
        return str(value).replace('<image>', '&lt;image&gt;')
    history = list(history)
    if history_actions is not None:
        history = history[-history_actions:] if history_actions else []
    for entry in (history[-history_images:] if history_images else []):
        if not allow_missing_images and not entry.get('image_key'):
            raise ValueError(f"missing historical screenshot at step {entry['ordinal']}")
    if not allow_missing_images and not current_image:
        raise ValueError('SFT requires a current screenshot')
    current_view = ('<image>\n' if current_image else
                    ('（当前页面暂无可用截图，仅根据当前文字观测判断。）\n'
                     if describe_missing_image else ''))
    tail = '# 当前观测\n' + current_view + text(observation) + '\n# 当前可执行的动作\n' + text(json.dumps(candidates, ensure_ascii=False, indent=2))
    tail += '\n只能从以上 JSON 候选中选择一个动作。选择滚动动作时，distance 应替换为范围内的整数。\n请预测你的下一个动作并给出动机。'
    reserve = max(RESPONSE_RESERVE, count_tokens(response, tokenizer))
    instructions = system_instruction if system_instruction is not None else system_prompt()
    if not current_image:
        instructions = instructions.replace('你会收到当前页面的截图；', '当前页面暂无可用截图；').replace(
            '最后一张截图是当前页面。', '所附截图均属于标注的历史步骤，不代表当前页面。')
    retained = list(history)
    while True:
        available = [i for i, entry in enumerate(retained) if entry.get('image_key')]
        image_indices = set(available[-history_images:] if history_images else [])
        entries = ['## 第 {ordinal} 步\n### 观测\n{image}{observation}\n### 动机\n{rationale}\n### 动作\n{action}'.format(
            **{k: text(entry[k]) for k in ('ordinal', 'observation', 'rationale')},
            image='<image>\n' if i in image_indices else '',
            action=text(json.dumps(entry['action_json'], ensure_ascii=False))) for i, entry in enumerate(retained)]
        profile_section = text(profile) + '\n' if profile else ''
        prompt = instructions + '\n\n' + profile_section + '# 历史\n' + ('\n'.join(entries) or '暂无历史操作。') + '\n' + tail
        images = [entry['image_key'] for i, entry in enumerate(retained) if i in image_indices]
        if current_image:
            images.append(current_image)
        tokens = count_tokens(prompt, tokenizer) + len(images) * IMAGE_TOKEN_COST + reserve
        if tokens <= cutoff_len:
            if prompt.count('<image>') != len(images):
                raise ValueError('image placeholders do not match the ordered image list')
            audit = {'history_actions': len(retained), 'history_images': len(image_indices),
                'history_dropped_for_budget': len(history) - len(retained), 'estimated_tokens': tokens}
            if allow_missing_images:
                audit.update(current_image_available=bool(current_image),
                             history_images_missing=sum(not entry.get('image_key') for entry in retained))
            return prompt, images, audit
        if not retained:
            raise ValueError('SFT profile/current observation/response exceeds cutoff_len without history')
        retained.pop(0)


DISABLED_MEDIA_ACTIONS = frozenset(("ipv_swipe_pic", "ipv_click_pic", "ipv_zoom_pic"))


def evaluation_prompt(prompt):
    """Remove media options, retaining historical actions and GT labels."""
    if not isinstance(prompt, str):
        return prompt
    parts = prompt.split("# 历史", 1)
    parts[0] = "\n".join(line for line in parts[0].split("\n")
                           if not any(a in line for a in DISABLED_MEDIA_ACTIONS))
    text = "# 历史".join(parts)
    marker = "# 当前可执行的动作"
    if marker in text:
        prefix, tail = text.rsplit(marker, 1)
        for action in DISABLED_MEDIA_ACTIONS:
            tail = re.sub(r'\{\s*"type"\s*:\s*"' + action + r'"\s*\}\s*,?', '', tail)
        tail = re.sub(r',\s*\]', '\n]', tail)
        text = prefix + marker + tail
    return text


VISION_TOKEN = "<|vision_start|><|image_pad|><|vision_end|>"


def render_prompt(prompt: str) -> str:
    content = prompt.replace("<image>", VISION_TOKEN)
    return f"<|im_start|>user\n{content}<|im_end|>\n<|im_start|>assistant\n"


def vllm_output_usage(output) -> tuple[int, int]:
    input_tokens = len(getattr(output, "prompt_token_ids", ()) or ())
    completions = getattr(output, "outputs", ()) or ()
    output_tokens = sum(
        len(getattr(completion, "token_ids", ()) or ()) for completion in completions
    )
    return input_tokens, output_tokens


def build_generation_input(prompt, images, tokenizer):
    """Use the checkpoint's non-thinking template without rearranging SFT content."""
    if prompt.count('<image>') != len(images):
        raise ValueError('rollout image placeholders do not match supplied images')
    messages = [{'role': 'user', 'content': prompt.replace('<image>', VISION_TOKEN)}]
    rendered = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=False, enable_thinking=False,
    )
    if rendered.count('<|image_pad|>') != len(images):
        raise ValueError('checkpoint chat template changed rollout image placeholders')
    result = {'prompt': rendered}
    if images:
        result['multi_modal_data'] = {'image': images}
    return result

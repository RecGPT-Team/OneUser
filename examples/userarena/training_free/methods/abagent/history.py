"""OPeRA preference summaries and semantic search over pre-episode history only."""
import hashlib
import json
import math
from pathlib import Path
import tempfile

PREFERENCE_PROMPT = """You are given a user's shopping browsing history. Assume the role of this user.
Write a concise user preferences summary in the first person.
Describe product categories, preferred brands, price sensitivity, shopping behavior,
and overall interests supported by the history. Do not repeat raw data or invent facts.
Shopping browsing history:
{history}
"""
SEARCH_SCHEMA = {"type": "object", "properties": {
    key: {"type": "array", "items": {"type": "string"}}
    for key in ("categories", "keywords", "product_types")
}, "required": ["categories", "keywords", "product_types"]}


def history_rows(session):
    return [f"{kind}: title={row.get('item_title', '')} | category={row.get('cate') or row.get('item_cate', '')} | price={row.get('item_price') or row.get('price', '')}"
            for kind, rows in (("clicked", session.user_click_list), ("bought", session.user_buy_list))
            for row in rows]


def activity_limits(sessions):
    counts = {}
    for session in sessions:
        user = session.visitor_id or session.session_id
        count = (sum(session.history_counts.values()) if session.history_counts
                 else len(session.user_click_list) + len(session.user_buy_list))
        if count > 0:
            counts[user] = min(counts.get(user, count), count)
    values = sorted(counts.values())
    if not values:
        return {}
    def quantile(q):
        i = (len(values) - 1) * q
        lo, hi = math.floor(i), math.ceil(i)
        return values[lo] + (values[hi] - values[lo]) * (i - lo)
    low, high = quantile(.3), quantile(.8)
    return {user: (15 if value <= low else 25 if value <= high else 40)
            for user, value in counts.items()}


class ShoppingHistory:
    def __init__(self, embedder):
        self.embedder = embedder
        self.rows = []
        self.vectors = []

    def bind(self, session):
        self.rows = history_rows(session)
        self.vectors = [self.embedder.encode(row) for row in self.rows]

    def search(self, categories=None, keywords=None, product_types=None):
        groups = [categories or [], keywords or [], product_types or []]
        if any(not isinstance(g, list) or any(not isinstance(x, str) for x in g) for g in groups):
            raise ValueError('history search terms must be arrays of strings')
        query = ', '.join(term for group in groups for term in group)
        if not query:
            return 'No search terms provided.'
        if not self.rows:
            return 'No related items found in shopping history.'
        vector = self.embedder.encode(query)
        def cosine(other):
            norm = math.sqrt(sum(x*x for x in vector) * sum(x*x for x in other))
            return sum(a*b for a, b in zip(vector, other)) / norm if norm else 0.
        ranked = sorted(enumerate(self.vectors), key=lambda pair: cosine(pair[1]), reverse=True)
        found = [self.rows[i] for i, v in ranked[:5] if cosine(v) > .25]
        return ('Shopping history items related to the current page:\n- ' + '\n- '.join(found)
                if found else 'No related items found in shopping history.')


def preference_summary(session, generate, cache_dir=None, cache_namespace=''):
    history = '\n'.join(history_rows(session))
    if not history:
        return 'No pre-episode shopping history is available.'
    prompt = PREFERENCE_PROMPT.format(history=history)
    cache = None
    if cache_dir:
        key = hashlib.sha256((cache_namespace + '\n' + prompt).encode()).hexdigest()
        cache = Path(cache_dir) / (key + '.json')
        if cache.is_file():
            return json.loads(cache.read_text())['shopping_preference']
    summary = generate(prompt).text.strip()
    if not summary:
        raise ValueError('empty shopping preference summary')
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode='w', dir=cache.parent, delete=False) as f:
            json.dump({'shopping_preference': summary}, f, ensure_ascii=False)
        Path(f.name).replace(cache)
    return summary

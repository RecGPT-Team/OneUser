from __future__ import annotations

import json

from oneuser.types import Block, Blocks, UserContext


class JsonProfile:
    """Serialize attributes, histories, and an optional visitor ID as JSON."""

    def build(self, user: UserContext) -> Blocks:
        payload = {
            "attributes": dict(user.attributes),
            "click_history": list(user.click_history),
            "purchase_history": list(user.purchase_history),
        }
        if user.visitor_id:
            payload["visitor_id"] = user.visitor_id
        return (Block("text", json.dumps(payload, ensure_ascii=False)),)

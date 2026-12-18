"""RecVerse OPeRA agent flow with UserArena's action vocabulary.

The evaluator commits OPeRA memory after each transition.
"""
import json
import re


def agent_class(source):
    class ShoppingAgent(source.Agent):
        def generate_reply(self, **kwargs):
            start = len(self.chat_messages)
            if self.long_term_memory is not None:
                memories = self.long_term_memory.read(list(self.chat_messages), **kwargs)
                self.chat_messages.extend(memories)
            self.chat_messages.extend(self.working_memory.read())
            response = self.llm.create(messages=self.messages)
            message = response.choices[0].message.model_dump()
            self.chat_messages.append(message)
            self.token_usage.append(response.usage.model_dump())
            match = re.search(r'```(?:json)?\s*(\{.*\})\s*```', message['content'], re.DOTALL)
            payload = json.loads(match.group(1) if match else message['content'])
            action = source.Action.from_json(payload['action'])
            memory = self.working_memory
            score = memory.memories[-1].match_score if memory.memories else 3
            action.fatigue = memory.fatigue_module.update(self.action_map[action.name].fatigue, score)
            return self.chat_messages[start:], action
    return ShoppingAgent

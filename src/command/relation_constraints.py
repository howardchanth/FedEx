"""Opt-in typed, duplicate-free XML decoding; no gold labels are consulted."""
from __future__ import annotations
from html.parser import HTMLParser

class _Entities(HTMLParser):
    def __init__(self):
        super().__init__()
        self.types = {}
    def handle_starttag(self, tag, attrs):
        if tag != "span":
            return
        attrs = dict(attrs)
        raw = attrs.get("data-entity-id", "")
        if not raw.isdigit():
            return
        entity_id = int(raw)
        label = attrs.get("class", "")
        if entity_id in self.types and self.types[entity_id] != label:
            raise ValueError("conflicting entity IDs in relation input")
        self.types[entity_id] = label

def typed_relation_candidates(context):
    entities = _Entities()
    entities.feed(context)
    heads = sorted(i for i, label in entities.types.items() if label == "problem")
    return [
        (f"problem_{label}", head, tail)
        for head in heads
        for tail, label in sorted(entities.types.items())
        if label in {"drug", "test", "treatment"} and head != tail
    ]


import weakref
_TOKEN_TRIES = weakref.WeakKeyDictionary()
_OPENING = "<relations>"
_CLOSING = "</relations>"

class _TextNode:
    def __init__(self):
        self.children = {}
        self.terminal = None
        self.options = {}
    def add(self, text, choice):
        node = self
        for depth, character in enumerate(text):
            node.options[choice] = text[depth:]
            node = node.children.setdefault(character, _TextNode())
        node.options[choice] = ""
        node.terminal = choice

class _TokenNode:
    def __init__(self):
        self.children = {}
        self.tokens = []
    def add(self, text, token):
        node = self
        for character in text:
            node = node.children.setdefault(character, _TokenNode())
        node.tokens.append(token)

def _ascii_token_trie(tokenizer):
    """ASCII pieces can cross XML boundaries; never tokenize XML units separately."""
    try:
        cached = _TOKEN_TRIES.get(tokenizer)
    except TypeError:
        cached = None
    if cached is not None:
        return cached
    pieces = {}
    eos = tokenizer.eos_token_id
    if hasattr(tokenizer, "get_vocab") and hasattr(tokenizer, "decode"):
        special = set(getattr(tokenizer, "all_special_ids", [])) | {eos}
        for token in sorted(set(tokenizer.get_vocab().values())):
            if token in special:
                continue
            text = tokenizer.decode([token], skip_special_tokens=False,
                                    clean_up_tokenization_spaces=False)
            if text and text.isascii():
                pieces[token] = text
    else:
        # Exact one-character tokenizer protocol used by lightweight fixtures.
        for code in range(32, 127):
            text = chr(code)
            encoded = list(tokenizer.encode(text, add_special_tokens=False))
            if len(encoded) != 1 or encoded[0] == eos:
                raise ValueError("tokenizer requires qualified ASCII decode/vocabulary")
            if encoded[0] in pieces and pieces[encoded[0]] != text:
                raise ValueError("ambiguous ASCII token fixture")
            pieces[encoded[0]] = text
    trie = _TokenNode()
    for token, text in pieces.items():
        trie.add(text, token)
    result = pieces, trie
    try:
        _TOKEN_TRIES[tokenizer] = result
    except TypeError:
        pass
    return result

class RelationPrefixConstraint:
    """Same typed duplicate-free XML language, including cross-boundary BPE tokens.

    The character automaton accepts a token only when its complete ASCII piece
    is a valid language prefix. A token may finish a tag and start the next tag
    or closing block. No gold labels or model logits enter this automaton.
    Independent suffix encodings provide a conservative closure/EOS route;
    this is a budget guard, not a new relation-count or selection policy.
    """
    def __init__(self, tokenizer, contexts, input_width, max_new_tokens):
        self.input_width = input_width
        self.budget = max_new_tokens
        self.eos = tokenizer.eos_token_id
        if (not isinstance(self.eos, int) or type(input_width) is not int
                or input_width < 0 or type(max_new_tokens) is not int):
            raise ValueError("relation constraints require EOS, input width and token budget")
        self.tokenizer = tokenizer
        self.pieces, self.token_trie = _ascii_token_trie(tokenizer)
        self.suffix_cost_cache = {}
        self.closure_cost_cache = {}
        self.roots, self.starts, self.counts, self.cache = [], [], [], []
        if self._encoded_cost(_OPENING + _CLOSING) + 1 > self.budget:
            raise ValueError("relation output budget cannot fit an empty block")
        for context in contexts:
            candidates = typed_relation_candidates(context)
            root = _TextNode()
            root.add(_CLOSING, -1)
            for choice, (label, head, tail) in enumerate(candidates):
                root.add(f'<relation type="{label}" head="{head}" tail="{tail}"></relation>', choice)
            start = _TextNode()
            start.add(_OPENING, -2)
            self.starts.append(start)
            self.roots.append(root)
            self.counts.append(len(candidates))
            self.cache.append(((), start, 0, False))

    def _encoded_cost(self, text):
        if text not in self.suffix_cost_cache:
            tokens = list(self.tokenizer.encode(text, add_special_tokens=False))
            if (not tokens or any(t == self.eos or t not in self.pieces for t in tokens)
                    or "".join(self.pieces[t] for t in tokens) != text):
                raise ValueError("tokenizer does not preserve required ASCII XML suffix")
            self.suffix_cost_cache[text] = len(tokens)
        return self.suffix_cost_cache[text]

    @staticmethod
    def _available(node, used):
        return any(choice < 0 or not used & (1 << choice) for choice in node.options)

    def _advance_character(self, row, node, used, closed, character):
        if closed or character not in node.children:
            raise ValueError("generated token violates relation constraint")
        node = node.children[character]
        if not self._available(node, used):
            raise ValueError("generated duplicate relation violates constraint")
        if node.terminal == -2:
            return self.roots[row], used, False
        if node.terminal == -1:
            return node, used, True
        if node.terminal is not None:
            return self.roots[row], used | (1 << node.terminal), False
        return node, used, False

    def _advance_token(self, row, node, used, closed, token):
        if closed:
            if token != self.eos:
                raise ValueError("unexpected token after closed relation output")
            return node, used, closed
        if token not in self.pieces:
            raise ValueError("generated token has no qualified ASCII piece")
        for character in self.pieces[token]:
            node, used, closed = self._advance_character(row, node, used, closed, character)
        return node, used, closed

    def _closure_cost(self, node, used, closed):
        if closed:
            return 1  # EOS
        key = node, used
        if key not in self.closure_cost_cache:
            costs = [
                self._encoded_cost(suffix + ("" if choice == -1 else _CLOSING)) + 1
                for choice, suffix in node.options.items()
                if choice < 0 or not used & (1 << choice)
            ]
            self.closure_cost_cache[key] = min(costs) if costs else self.budget + 1
        return self.closure_cost_cache[key]

    def __call__(self, batch_id, input_ids):
        prefix = tuple(input_ids[self.input_width:].tolist())
        prior, node, used, closed = self.cache[batch_id]
        if prefix[:len(prior)] != prior:
            prior, node, used, closed = (), self.starts[batch_id], 0, False
        for token in prefix[len(prior):]:
            node, used, closed = self._advance_token(batch_id, node, used, closed, token)
        self.cache[batch_id] = prefix, node, used, closed
        if closed:
            return [self.eos]
        remaining = self.budget - len(prefix)
        allowed = []
        stack = [(self.token_trie, node, used, closed)]
        while stack:
            token_node, state_node, state_used, state_closed = stack.pop()
            if state_closed:
                continue
            for character in token_node.children.keys() & state_node.children.keys():
                child = token_node.children[character]
                try:
                    next_node, next_used, next_closed = self._advance_character(
                        batch_id, state_node, state_used, state_closed, character)
                except ValueError:
                    continue
                if child.tokens and self._closure_cost(next_node, next_used, next_closed) <= remaining - 1:
                    allowed.extend(child.tokens)
                if child.children and not next_closed:
                    stack.append((child, next_node, next_used, next_closed))
        if not allowed:
            raise ValueError("relation grammar exhausted its reserved output budget")
        return sorted(set(allowed))

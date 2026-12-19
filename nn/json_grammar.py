from __future__ import annotations

from dataclasses import dataclass, field
import json
import numpy as np


@dataclass
class _SchemaNode:
    kind: str = "any"
    prop_names: list[str] = field(default_factory=list)
    prop_literals: list[bytes] = field(default_factory=list)
    prop_schemas: list[int] = field(default_factory=list)
    required_mask: int = 0
    additional_props: bool = True
    item_schema: int = 0
    min_items: int = 0
    max_items: int = 0x3FFFFFFF
    has_enum: bool = False
    enum_literals: list[bytes] = field(default_factory=list)


@dataclass
class _Frame:
    kind: str
    schema_idx: int
    visited_mask: int = 0
    cand_mask: int = 0
    key_pos: int = 0
    active_prop: int = -1
    count: int = 0
    key_free_str: bool = False
    key_esc: int = 0
    key_uhex: int = 0
    key_utf8_rem: int = 0
    key_utf8_lead: int = 0

    def clone(self) -> "_Frame":
        return _Frame(
            self.kind,
            self.schema_idx,
            self.visited_mask,
            self.cand_mask,
            self.key_pos,
            self.active_prop,
            self.count,
            self.key_free_str,
            self.key_esc,
            self.key_uhex,
            self.key_utf8_rem,
            self.key_utf8_lead,
        )


@dataclass
class JsonAutomatonState:
    stack: list[_Frame] = field(default_factory=list)
    lex: str = "none"
    root_started: bool = False
    root_self_delimited: bool = False
    num_int_only: bool = False
    num_phase: str = "int"
    str_esc: int = 0
    str_uhex: int = 0
    str_utf8_rem: int = 0
    str_utf8_lead: int = 0
    enum_schema: int = -1
    lit_pos: int = 0
    enum_mask: int = 0
    fixed_lit: bytes = b""
    ws_run: int = 0

    def clone(self) -> "JsonAutomatonState":
        return JsonAutomatonState(
            [f.clone() for f in self.stack],
            self.lex,
            self.root_started,
            self.root_self_delimited,
            self.num_int_only,
            self.num_phase,
            self.str_esc,
            self.str_uhex,
            self.str_utf8_rem,
            self.str_utf8_lead,
            self.enum_schema,
            self.lit_pos,
            self.enum_mask,
            self.fixed_lit,
            self.ws_run,
        )


def _step_utf8_str_byte(b: int, esc: int, uhex: int, urem: int, ulead: int) -> tuple[bool, int, int, int, int, bool]:
    if urem > 0:
        if (b & 0xC0) != 0x80:
            return False, esc, uhex, urem, ulead, False
        if ulead == 0xE0 and b < 0xA0:
            return False, esc, uhex, urem, ulead, False
        if ulead == 0xED and b >= 0xA0:
            return False, esc, uhex, urem, ulead, False
        if ulead == 0xF0 and b < 0x90:
            return False, esc, uhex, urem, ulead, False
        if ulead == 0xF4 and b >= 0x90:
            return False, esc, uhex, urem, ulead, False
        return True, esc, uhex, urem - 1, 0, False
    if uhex > 0:
        is_hx = (48 <= b <= 57) or (65 <= b <= 70) or (97 <= b <= 102)
        if not is_hx:
            return False, esc, uhex, urem, ulead, False
        return True, esc, uhex - 1, urem, ulead, False
    if esc:
        if b in (34, 92, 47, 98, 102, 110, 114, 116):
            return True, 0, 0, 0, 0, False
        if b == 117:
            return True, 0, 4, 0, 0, False
        return False, 0, 0, 0, 0, False
    if b == 34:
        return True, 0, 0, 0, 0, True
    if b == 92:
        return True, 1, 0, 0, 0, False
    if b < 0x20:
        return False, 0, 0, 0, 0, False
    if b < 0x80:
        return True, 0, 0, 0, 0, False
    if 0xC2 <= b <= 0xDF:
        return True, 0, 0, 1, 0, False
    if 0xE0 <= b <= 0xEF:
        return True, 0, 0, 2, b, False
    if 0xF0 <= b <= 0xF4:
        return True, 0, 0, 3, b, False
    return False, 0, 0, 0, 0, False


class JsonSchemaConstraint:
    def __init__(
        self,
        tokenizer,
        vocab_size: int | None = None,
        *,
        schema: dict | str | None = None,
        stop_token_ids: set[int] | tuple[int, ...] = (),
    ):
        self.vocab_size = int(vocab_size if vocab_size is not None else tokenizer.vocab_size)
        self._nodes: list[_SchemaNode] = [_SchemaNode(kind="any")]
        if schema is None:
            self._nodes.append(_SchemaNode(kind="any_container"))
            self._root_idx = 1
        else:
            schema_obj = json.loads(schema) if isinstance(schema, str) else dict(schema)
            self._root_idx = self._compile_schema(schema_obj)

        stops = set(int(s) for s in (stop_token_ids or ()) if 0 <= int(s) < self.vocab_size)
        if getattr(tokenizer, "eos_id", -1) >= 0 and int(tokenizer.eos_id) < self.vocab_size:
            stops.add(int(tokenizer.eos_id))
        self._stop_ids = sorted(stops)
        self._stop_set = set(self._stop_ids)

        self._tok_bytes: list[bytes | None] = [None] * self.vocab_size
        lim = min(self.vocab_size, int(tokenizer.vocab_size))
        for tid in range(lim):
            if tid in self._stop_set:
                continue
            raw, is_sp = tokenizer.token_raw_bytes(tid)
            if not is_sp and raw:
                self._tok_bytes[tid] = raw

        self._state = JsonAutomatonState()
        self.reset()

    def _compile_schema(self, obj: dict) -> int:
        if not isinstance(obj, dict):
            return 0
        if "const" in obj:
            lit = json.dumps(obj["const"], ensure_ascii=False).encode("utf-8")
            self._nodes.append(_SchemaNode(kind="string", has_enum=True, enum_literals=[lit]))
            return len(self._nodes) - 1
        if "enum" in obj and isinstance(obj["enum"], (list, tuple)) and len(obj["enum"]) > 0:
            lits = [json.dumps(v, ensure_ascii=False).encode("utf-8") for v in obj["enum"]]
            self._nodes.append(_SchemaNode(kind="string", has_enum=True, enum_literals=lits))
            return len(self._nodes) - 1

        ty = str(obj.get("type", "")).lower()
        if not ty:
            if "properties" in obj:
                ty = "object"
            elif "items" in obj:
                ty = "array"
            else:
                ty = "any"

        my_idx = len(self._nodes)
        self._nodes.append(_SchemaNode(kind=ty))

        if ty == "object":
            props = obj.get("properties")
            add_p = bool(obj.get("additionalProperties", props is None))
            req_set = set(str(x) for x in obj.get("required", ()))
            p_names, p_lits, p_sch = [], [], []
            req_mask = 0
            if isinstance(props, dict):
                for idx, (k, sub) in enumerate(props.items()):
                    c_idx = self._compile_schema(sub if isinstance(sub, dict) else {})
                    p_names.append(str(k))
                    p_lits.append(json.dumps(str(k), ensure_ascii=False).encode("utf-8"))
                    p_sch.append(c_idx)
                    if str(k) in req_set:
                        req_mask |= (1 << idx)
            self._nodes[my_idx] = _SchemaNode(
                kind="object",
                prop_names=p_names,
                prop_literals=p_lits,
                prop_schemas=p_sch,
                required_mask=req_mask,
                additional_props=add_p,
            )
        elif ty == "array":
            it_idx = self._compile_schema(obj["items"]) if isinstance(obj.get("items"), dict) else 0
            mn_i = max(0, int(obj.get("minItems", 0)))
            mx_i = max(0, int(obj.get("maxItems", 0x3FFFFFFF)))
            self._nodes[my_idx] = _SchemaNode(kind="array", item_schema=it_idx, min_items=mn_i, max_items=mx_i)
        elif ty in {"string", "integer", "number", "boolean", "null"}:
            self._nodes[my_idx] = _SchemaNode(kind=ty)
        else:
            self._nodes[my_idx] = _SchemaNode(kind="any")
        return my_idx

    def reset(self) -> None:
        self._state = JsonAutomatonState(stack=[_Frame("expect_val", self._root_idx)])

    @property
    def state(self) -> JsonAutomatonState:
        return self._state

    def is_complete(self, st: JsonAutomatonState | None = None) -> bool:
        s = self._state if st is None else st
        if not s.root_started or len(s.stack) != 0:
            return False
        if s.lex == "none":
            return True
        if s.lex == "number":
            return s.num_phase in {"zero", "int", "frac", "exp_digits"}
        return False

    def is_self_delimited_complete(self, st: JsonAutomatonState | None = None) -> bool:
        s = self._state if st is None else st
        return bool(s.root_started and len(s.stack) == 0 and s.lex == "none" and s.root_self_delimited)

    def _step_byte(self, st: JsonAutomatonState, b: int) -> bool:
        for _ in range(8):
            if st.lex == "free_str":
                ok, st.str_esc, st.str_uhex, st.str_utf8_rem, st.str_utf8_lead, closed = _step_utf8_str_byte(
                    b, st.str_esc, st.str_uhex, st.str_utf8_rem, st.str_utf8_lead
                )
                if not ok:
                    return False
                if closed:
                    st.lex = "none"
                return True

            if st.lex == "enum_lit":
                sn = self._nodes[st.enum_schema]
                nxt_m = 0
                done_m = 0
                for i, lit in enumerate(sn.enum_literals):
                    if ((st.enum_mask >> i) & 1) == 0:
                        continue
                    if st.lit_pos < len(lit) and lit[st.lit_pos] == b:
                        if st.lit_pos + 1 == len(lit):
                            done_m |= (1 << i)
                        else:
                            nxt_m |= (1 << i)
                if done_m and not nxt_m:
                    st.lex = "none"
                    return True
                if nxt_m:
                    st.enum_mask = nxt_m
                    st.lit_pos += 1
                    return True
                return False

            if st.lex == "fixed_lit":
                if st.lit_pos >= len(st.fixed_lit) or st.fixed_lit[st.lit_pos] != b:
                    return False
                st.lit_pos += 1
                if st.lit_pos == len(st.fixed_lit):
                    st.lex = "none"
                return True

            if st.lex == "number":
                ph = st.num_phase
                if ph == "minus":
                    if b == 48:
                        st.num_phase = "zero"
                        return True
                    if 49 <= b <= 57:
                        st.num_phase = "int"
                        return True
                    return False
                if ph == "zero":
                    if 48 <= b <= 57:
                        return False
                    if not st.num_int_only and b == 46:
                        st.num_phase = "dot"
                        return True
                    if not st.num_int_only and b in (69, 101):
                        st.num_phase = "exp_sign"
                        return True
                    st.lex = "none"
                    continue
                if ph == "int":
                    if 48 <= b <= 57:
                        return True
                    if not st.num_int_only and b == 46:
                        st.num_phase = "dot"
                        return True
                    if not st.num_int_only and b in (69, 101):
                        st.num_phase = "exp_sign"
                        return True
                    st.lex = "none"
                    continue
                if ph == "dot":
                    if 48 <= b <= 57:
                        st.num_phase = "frac"
                        return True
                    return False
                if ph == "frac":
                    if 48 <= b <= 57:
                        return True
                    if b in (69, 101):
                        st.num_phase = "exp_sign"
                        return True
                    st.lex = "none"
                    continue
                if ph == "exp_sign":
                    if b in (43, 45):
                        st.num_phase = "exp_need"
                        return True
                    if 48 <= b <= 57:
                        st.num_phase = "exp_digits"
                        return True
                    return False
                if ph == "exp_need":
                    if 48 <= b <= 57:
                        st.num_phase = "exp_digits"
                        return True
                    return False
                if ph == "exp_digits":
                    if 48 <= b <= 57:
                        return True
                    st.lex = "none"
                    continue

            if not st.stack:
                if b not in (32, 10) or st.ws_run >= 2:
                    return False
                st.ws_run += 1
                return True

            top = st.stack[-1]
            sn = self._nodes[top.schema_idx]

            if top.kind == "obj_in_key":
                if top.key_free_str:
                    ok, top.key_esc, top.key_uhex, top.key_utf8_rem, top.key_utf8_lead, closed = _step_utf8_str_byte(
                        b, top.key_esc, top.key_uhex, top.key_utf8_rem, top.key_utf8_lead
                    )
                    if not ok:
                        return False
                    if closed:
                        top.kind = "obj_colon"
                        top.active_prop = -1
                    return True
                nxt_m = 0
                matched_p = -1
                for p_i, plit in enumerate(sn.prop_literals):
                    if ((top.cand_mask >> p_i) & 1) == 0:
                        continue
                    if top.key_pos < len(plit) and plit[top.key_pos] == b:
                        if top.key_pos + 1 == len(plit):
                            matched_p = p_i
                        else:
                            nxt_m |= (1 << p_i)
                if matched_p >= 0 and not nxt_m:
                    top.visited_mask |= (1 << matched_p)
                    top.active_prop = matched_p
                    top.kind = "obj_colon"
                    return True
                if nxt_m:
                    top.cand_mask = nxt_m
                    top.key_pos += 1
                    return True
                return False

            if b in (32, 10):
                if not st.root_started or st.ws_run >= 2:
                    return False
                st.ws_run += 1
                return True
            if b in (9, 13):
                return False
            st.ws_run = 0

            if top.kind in ("obj_open", "obj_key"):
                if b == 125 and top.kind == "obj_open":
                    if (top.visited_mask & sn.required_mask) != sn.required_mask:
                        return False
                    st.stack.pop()
                    return True
                if b != 34:
                    return False
                avail = 0
                for p_i in range(len(sn.prop_literals)):
                    if ((top.visited_mask >> p_i) & 1) == 0:
                        avail |= (1 << p_i)
                if avail and not sn.additional_props:
                    top.kind = "obj_in_key"
                    top.key_free_str = False
                    top.cand_mask = avail
                    top.key_pos = 1
                    return True
                if sn.additional_props:
                    top.kind = "obj_in_key"
                    top.key_free_str = True
                    top.key_esc = 0
                    top.key_uhex = 0
                    top.key_utf8_rem = 0
                    top.key_utf8_lead = 0
                    return True
                return False

            if top.kind == "obj_colon":
                if b != 58:
                    return False
                c_idx = sn.prop_schemas[top.active_prop] if top.active_prop >= 0 else 0
                top.kind = "obj_after_val"
                if len(st.stack) >= 32:
                    return False
                st.stack.append(_Frame("expect_val", c_idx))
                return True

            if top.kind == "obj_after_val":
                if b == 125:
                    if (top.visited_mask & sn.required_mask) != sn.required_mask:
                        return False
                    st.stack.pop()
                    return True
                if b == 44:
                    all_m = (1 << len(sn.prop_literals)) - 1
                    has_unvis = (top.visited_mask & all_m) != all_m
                    if not sn.additional_props and not has_unvis:
                        return False
                    top.kind = "obj_key"
                    return True
                return False

            if top.kind == "arr_open":
                if b == 93:
                    if sn.min_items > 0:
                        return False
                    st.stack.pop()
                    return True
                if sn.max_items <= 0 or len(st.stack) >= 32:
                    return False
                top.kind = "arr_after_val"
                top.count = 1
                st.stack.append(_Frame("expect_val", sn.item_schema))
                continue

            if top.kind == "arr_after_val":
                if b == 93:
                    if top.count < sn.min_items:
                        return False
                    st.stack.pop()
                    return True
                if b == 44:
                    if top.count >= sn.max_items or len(st.stack) >= 32:
                        return False
                    top.count += 1
                    st.stack.append(_Frame("expect_val", sn.item_schema))
                    return True
                return False

            if top.kind == "expect_val":
                is_root = (not st.root_started) and (len(st.stack) == 1)
                nk = sn.kind

                if sn.has_enum:
                    m0 = 0
                    done0 = 0
                    for i, lit in enumerate(sn.enum_literals):
                        if lit and lit[0] == b:
                            if len(lit) == 1:
                                done0 |= (1 << i)
                            else:
                                m0 |= (1 << i)
                    if not m0 and not done0:
                        return False
                    sidx = top.schema_idx
                    st.stack.pop()
                    if is_root:
                        st.root_started = True
                        st.root_self_delimited = True
                    if m0:
                        st.lex = "enum_lit"
                        st.enum_schema = sidx
                        st.enum_mask = m0
                        st.lit_pos = 1
                    return True

                if b == 123 and nk in ("object", "any", "any_container"):
                    if is_root:
                        st.root_started = True
                        st.root_self_delimited = True
                    top.kind = "obj_open"
                    top.visited_mask = 0
                    return True

                if b == 91 and nk in ("array", "any", "any_container"):
                    if is_root:
                        st.root_started = True
                        st.root_self_delimited = True
                    top.kind = "arr_open"
                    top.count = 0
                    return True

                if b == 34 and nk in ("string", "any"):
                    st.stack.pop()
                    if is_root:
                        st.root_started = True
                        st.root_self_delimited = True
                    st.lex = "free_str"
                    st.str_esc = 0
                    st.str_uhex = 0
                    st.str_utf8_rem = 0
                    st.str_utf8_lead = 0
                    return True

                if b in (116, 102) and nk in ("boolean", "any"):
                    st.stack.pop()
                    if is_root:
                        st.root_started = True
                        st.root_self_delimited = True
                    st.lex = "fixed_lit"
                    st.fixed_lit = b"true" if b == 116 else b"false"
                    st.lit_pos = 1
                    return True

                if b == 110 and nk in ("null", "any"):
                    st.stack.pop()
                    if is_root:
                        st.root_started = True
                        st.root_self_delimited = True
                    st.lex = "fixed_lit"
                    st.fixed_lit = b"null"
                    st.lit_pos = 1
                    return True

                if (b == 45 or (48 <= b <= 57)) and nk in ("integer", "number", "any"):
                    st.stack.pop()
                    if is_root:
                        st.root_started = True
                        st.root_self_delimited = False
                    st.lex = "number"
                    st.num_int_only = (nk == "integer")
                    st.num_phase = "minus" if b == 45 else ("zero" if b == 48 else "int")
                    return True
                return False
        return False

    def try_advance_token(self, tok_id: int, st: JsonAutomatonState | None = None) -> JsonAutomatonState | None:
        tid = int(tok_id)
        if tid < 0 or tid >= self.vocab_size:
            return None
        cur = (self._state if st is None else st).clone()
        if tid in self._stop_set:
            return cur if self.is_complete(cur) else None
        raw = self._tok_bytes[tid]
        if not raw:
            return None
        for b in raw:
            if not self._step_byte(cur, b):
                return None
        return cur

    def commit_token(self, tok_id: int) -> bool:
        nxt = self.try_advance_token(tok_id)
        if nxt is None:
            return False
        self._state = nxt
        return True

    def compute_bitmask(self, st: JsonAutomatonState | None = None) -> np.ndarray:
        base = self._state if st is None else st
        words = (self.vocab_size + 31) // 32
        mask = np.zeros((words,), dtype=np.uint32)

        first_ok = [False] * 256
        for b in range(256):
            pr = base.clone()
            first_ok[b] = self._step_byte(pr, b)

        eof_ok = self.is_complete(base)
        self_done = self.is_self_delimited_complete(base)
        allowed = 0

        for tid in range(self.vocab_size):
            if tid in self._stop_set:
                if eof_ok:
                    mask[tid >> 5] |= np.uint32(1 << (tid & 31))
                    allowed += 1
                continue
            if self_done:
                continue
            raw = self._tok_bytes[tid]
            if not raw or not first_ok[raw[0]]:
                continue
            if len(raw) == 1:
                mask[tid >> 5] |= np.uint32(1 << (tid & 31))
                allowed += 1
                continue
            cur = base.clone()
            ok = True
            for b in raw:
                if not self._step_byte(cur, b):
                    ok = False
                    break
            if ok:
                mask[tid >> 5] |= np.uint32(1 << (tid & 31))
                allowed += 1

        if allowed == 0 and self._stop_ids:
            sid = self._stop_ids[0]
            mask[sid >> 5] |= np.uint32(1 << (sid & 31))
        return mask

    def mask_logits_inplace(self, logits: np.ndarray, bitmask: np.ndarray | None = None) -> np.ndarray:
        bm = self.compute_bitmask() if bitmask is None else np.asarray(bitmask, dtype=np.uint32).reshape(-1)
        arr = np.asarray(logits)
        v_dim = int(arr.shape[-1])
        bits = np.unpackbits(bm.view(np.uint8), bitorder="little")[:v_dim].astype(bool)
        if np.any(bits):
            arr[..., ~bits] = -np.inf
        return arr

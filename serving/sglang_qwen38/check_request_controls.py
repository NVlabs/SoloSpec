# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
"""Check request controls on an idle SoloSpec or ordinary SGLang HTTP server."""
import argparse
import json
import re
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def call(url, route, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    req = Request(url.rstrip("/") + route, data, {"Content-Type": "application/json"})
    try:
        with urlopen(req, timeout=120) as reply:
            if reply.headers.get_content_type() == "text/event-stream":
                chunks = [json.loads(line[6:]) for line in reply if line.startswith(b"data: {")]
                return reply.status, chunks
            return reply.status, json.load(reply)
    except HTTPError as error:
        return error.code, error.read().decode(errors="replace")


def solospec_rejection(reply, name):
    if not isinstance(reply, str):
        return False
    try:
        payload = json.loads(reply)
        message = payload.get("error", payload)["message"]
    except (AttributeError, KeyError, TypeError, ValueError):
        return False
    return message.startswith("SoloSpec does not support ") and name in message


def check(url, ordinary=False, expected_context_length=None, expected_bos_token_id=None):
    records = {}
    failures = []
    prompt = "Complete the sequence: one, two, three,"
    greedy = {"temperature": 0, "max_new_tokens": 8}

    def record(name, route, payload, status, accepts):
        actual, reply = call(url, route, payload)
        data = {"status": actual}
        try:
            passed = actual == status and accepts(reply)
        except (AttributeError, IndexError, KeyError, TypeError) as exc:
            data["unexpected_response"] = str(exc)
            passed = False
        data["passed"] = passed
        if isinstance(reply, dict):
            if "output_ids" in reply:
                data["ids"] = reply["output_ids"]
                data["finish"] = reply.get("meta_info", {}).get("finish_reason")
            elif "tokens" in reply:
                data.update(count=reply.get("count"), max_model_len=reply.get("max_model_len"))
        elif isinstance(reply, str):
            data["error"] = reply
        if not passed:
            failures.append(name)
        records[name] = data
        return reply

    def native(params):
        return {"text": prompt, "sampling_params": params}

    plain = record("plain", "/generate", native(greedy), 200,
                   lambda r: len(r.get("output_ids", [])) == 8)
    if "plain" in failures:
        return {"checks": records, "failed": failures}
    ids = plain["output_ids"]
    stop = ids[1]
    stop_at = ids.index(stop) + 1
    record("stop", "/generate", native({**greedy, "stop_token_ids": [stop]}), 200,
           lambda r: r["output_ids"] == ids[:stop_at] and r["meta_info"]["finish_reason"]["type"] == "stop")
    neutral = {"logit_bias": {}, "min_new_tokens": 0, "presence_penalty": 0,
               "frequency_penalty": 0, "repetition_penalty": 1, "regex": None,
               "ebnf": None, "json_schema": None, "structural_tag": None}
    record("neutral", "/generate", native({**greedy, **neutral}), 200,
           lambda r: r["output_ids"] == plain["output_ids"])

    for name, extra in (("greedy_bias", {}), ("sampled_bias", {"temperature": 1, "top_k": 20, "top_p": 0.95})):
        params = {**greedy, **extra, "logit_bias": {"1000": 100}}
        record(name, "/generate", native(params), 200 if ordinary else 400,
               (lambda r: r["output_ids"] == [1000] * 8) if ordinary else (lambda r: solospec_rejection(r, "logit_bias")))
    minimum = {**greedy, "min_new_tokens": 7, "stop_token_ids": [stop]}
    record("minimum", "/generate", native(minimum), 200 if ordinary else 400,
           (lambda r: len(r["output_ids"]) >= 7) if ordinary else (lambda r: solospec_rejection(r, "min_new_tokens")))

    penalties = {"presence_penalty": 2, "frequency_penalty": 2, "repetition_penalty": 2}
    penalty_prompts = {"presence_penalty": ("Once upon a time", 9),
                       "frequency_penalty": ("Repeat ha repeatedly without any other words: ha ha ha ha ha ha", 6)}
    penalty_prompts["repetition_penalty"] = penalty_prompts["frequency_penalty"]
    references = {}
    for name, value in penalties.items():
        text, cap = penalty_prompts[name]
        params = {"temperature": 0, "max_new_tokens": cap}
        if ordinary and text not in references:
            baseline = record(name + "_reference", "/generate", {"text": text, "sampling_params": params},
                              200, lambda r: bool(r["output_ids"]))
            references[text] = baseline.get("output_ids") if isinstance(baseline, dict) else None
        record(name, "/generate", {"text": text, "sampling_params": {**params, name: value}}, 200 if ordinary else 400,
               (lambda r: bool(r["output_ids"]) and r["output_ids"] != references[text]) if ordinary
               else (lambda r, key=name: solospec_rejection(r, key)))

    regex = "Z{1,3}"
    record("regex", "/generate", native({**greedy, "regex": regex}), 200 if ordinary else 400,
           (lambda r: re.fullmatch(regex, r["text"]) is not None) if ordinary else (lambda r: solospec_rejection(r, "regex")))

    if not ordinary:
        record("mixed_batch", "/generate", {"text": [prompt, prompt], "sampling_params": [greedy, minimum]}, 400,
               lambda r: solospec_rejection(r, "min_new_tokens"))
        record("native_stream", "/generate", {**native(minimum), "stream": True}, 400,
               lambda r: solospec_rejection(r, "min_new_tokens"))
        json_schema = {"type": "object", "properties": {}}
        tag = {"type": "structural_tag", "structures": [{"begin": "<x>", "schema": json_schema, "end": "</x>"}],
               "triggers": ["<x>"]}
        grammar = {"regex": regex, "ebnf": 'root ::= "Z"', "json_schema": json.dumps(json_schema),
                   "structural_tag": json.dumps(tag)}
        for name, value in grammar.items():
            record("native_stream_" + name, "/generate", {**native({**greedy, name: value}), "stream": True}, 400,
                   lambda r, key=name: solospec_rejection(r, key))
        _, models = call(url, "/v1/models")
        model = models["data"][0]["id"]
        for route, body in (("/v1/completions", {"prompt": prompt}),
                            ("/v1/chat/completions", {"messages": [{"role": "user", "content": prompt}]})):
            openai = {"model": model, **body, "max_tokens": 8}
            record(route + "_unconstrained", route, {**openai, "max_tokens": 2, "response_format": {"type": "text"}},
                   200, lambda r: bool(r.get("choices")))
            controls = [(key, {key: value}) for key, value in {"min_tokens": 7, "logit_bias": {"1000": 100},
                                                              **penalties, "regex": regex, "ebnf": grammar["ebnf"]}.items()]
            controls.extend([
                ("json_schema", {"response_format": {"type": "json_object"}}),
                ("json_schema", {"response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": json_schema}}}),
                ("structural_tag", {"response_format": tag}),
            ])
            if route == "/v1/chat/completions":
                tool = {"type": "function", "function": {"name": "answer", "parameters": json_schema}}
                record("unconstrained_tool_choice", route, {**openai, "max_tokens": 2, "tool_choice": "none", "tools": [tool]},
                       200, lambda r: bool(r.get("choices")))
                controls.append(("json_schema", {"tool_choice": "required", "tools": [tool]}))
            for stream in (False, True):
                for name, field in controls:
                    key = next(iter(field))
                    if key == "response_format":
                        key += "_" + field[key]["type"]
                    label = route + ("_stream_" if stream else "_nonstream_") + key
                    record(label, route, {**openai, "stream": stream, **field}, 400,
                           lambda r, name=name: solospec_rejection(r, name))

    if expected_context_length is not None or expected_bos_token_id is not None:
        tokenizations = {}
        for with_special in (False, True):
            tokenizations[with_special] = record(
                f"tokenize_special_{with_special}", "/v1/tokenize", {"prompt": prompt, "add_special_tokens": with_special},
                200, lambda r: r["count"] == len(r["tokens"]) > 0
                and (expected_context_length is None or r["max_model_len"] == expected_context_length),
            )
        if expected_bos_token_id is not None:
            plain_ids = tokenizations[False].get("tokens", []) if isinstance(tokenizations[False], dict) else []
            with_bos = tokenizations[True].get("tokens", []) if isinstance(tokenizations[True], dict) else []
            matched = bool(plain_ids) and expected_bos_token_id not in plain_ids and with_bos == [expected_bos_token_id, *plain_ids]
            records["tokenize_bos"] = {"passed": matched, "plain_ids": plain_ids, "with_bos": with_bos}
            if not matched:
                failures.append("tokenize_bos")
        record("tokenize_chat", "/v1/tokenize", {"messages": [{"role": "user", "content": prompt}]}, 200,
               lambda r: r["count"] == len(r["tokens"]) > len(tokenizations[False]["tokens"])
               and (expected_context_length is None or r["max_model_len"] == expected_context_length))
    record("healthy_after_controls", "/generate", native(greedy), 200, lambda r: r["output_ids"] == plain["output_ids"])
    record("healthy_stream", "/generate", {**native({"temperature": 0, "max_new_tokens": 2}), "stream": True},
           200, lambda chunks: bool(chunks) and all("output_ids" in chunk for chunk in chunks))
    return {"checks": records, "failed": failures}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:30000")
    parser.add_argument("--ordinary", action="store_true", help="Check ordinary autoregressive generation.")
    parser.add_argument("--expected-context-length", type=int, help="Also check /v1/tokenize against this server limit.")
    parser.add_argument("--expected-bos-token-id", type=int, help="Check that tokenization prepends this BOS ID exactly once.")
    args = parser.parse_args()
    result = check(args.url, args.ordinary, args.expected_context_length, args.expected_bos_token_id)
    print(json.dumps(result, indent=2))
    raise SystemExit(bool(result["failed"]))


if __name__ == "__main__":
    main()

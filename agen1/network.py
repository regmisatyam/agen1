import asyncio
from collections import deque
import json
import os
import re
from urllib.parse import urlsplit


class HTTPError(RuntimeError):
    def __init__(self, message, retryable=False, retry_after=0):
        super().__init__(message)
        self.retryable = retryable
        self.retry_after = retry_after


class HTTP:
    """Cancellable HTTP with system/proxy CA trust and a hard request deadline."""
    def __init__(self, timeout=60):
        self.timeout = timeout

    async def request(self, url, *, headers=None, body=None, max_bytes=2_000_000, timeout=None):
        """timeout overrides the client's deadline for this request, e.g. for a long model reply."""
        timeout = timeout or self.timeout
        if urlsplit(url).scheme not in ("http", "https"):
            raise ValueError("Only HTTP(S) URLs are supported")
        import base64
        import sys
        from pathlib import Path
        # Child isolation lets cancellation terminate even slow-drip socket reads.
        proc = await asyncio.create_subprocess_exec(sys.executable, str(Path(__file__).with_name("http_worker.py")),
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        try:
            payload = json.dumps({"url": url, "headers": headers or {}, "body": body,
                                  "timeout": timeout, "max_bytes": max_bytes}).encode()
            try:
                stdout, stderr = await asyncio.wait_for(proc.communicate(payload), timeout=timeout)
            except TimeoutError as e:
                raise HTTPError(f"Request to {urlsplit(url).hostname} exceeded {timeout:.0f}s", True) from e
            if proc.returncode:
                raise HTTPError("HTTP helper failed; check URL and configured CA trust", False)
            result = json.loads(stdout)
            if "error" in result:
                raise HTTPError(result["error"], result.get("retryable", False), result.get("retry_after", 0))
            return base64.b64decode(result["data"])
        finally:
            if proc.returncode is None:
                proc.kill()
            await proc.wait()

    async def json(self, url, **kwargs):
        try:
            return json.loads(await self.request(url, **kwargs))
        except json.JSONDecodeError as e:
            # Usually a cut-off body or a proxy error page, so a retry can succeed.
            raise HTTPError(f"Invalid JSON from {urlsplit(url).hostname}: {e}", True) from e


# Servers word this differently; vLLM says "maximum context length is N tokens", and newer
# vLLM behind LiteLLM says "max_tokens=... cannot be greater than max_model_len=max_total_tokens=N".
OVERFLOW = re.compile(r"context.{0,20}(length|size|window)|max_model_len|reduce the length|too many tokens|prompt is too long", re.I)
REPORTED_LIMIT = re.compile(r"(?:max_model_len(?:\s*=\s*[A-Za-z_]+)*\s*[=:]?\s*|context (?:length|window)\D{0,12}?)(\d{3,})", re.I)
# Used when neither the user nor the server says how large the window is.
DEFAULT_CONTEXT_LIMIT = 100_000
MODEL_LIMIT_KEYS = ("max_model_len", "context_length", "max_context_length", "context_window")
REPORTED_PROMPT = re.compile(r"(\d+)(?: in the messages| input tokens)", re.I)
# Stay a little under the window: token counts here are estimates.
WINDOW_USE = .95
CUT_MARK = "\n...[cut to fit the model's context limit]"
# A reply cut off at the output limit is retried with up to this many output tokens.
OUTPUT_CAP = 16_384
# Slowest generation speed assumed when giving a long reply time to finish, in tokens per second.
MIN_TOKENS_PER_SECOND = 25


# Most lines of code one reply writes. A longer file is written in parts, so that no reply is cut
# off at the output limit and each part is written against the file as it really is.
PART_LINES = 250


def reply_chars(output_tokens):
    """Characters of code one reply holds: code runs about three characters per token, and the
    JSON around it needs a margin."""
    return int(output_tokens * 3 * .6) // 500 * 500 or 1000


def code_part_lines(output_tokens):
    """Lines per part when writing code: what one reply holds at about 45 characters a line,
    and at most PART_LINES even when the output limit is large (32K or 64K tokens)."""
    return max(40, min(PART_LINES, reply_chars(output_tokens) // 45 // 10 * 10))


def auto_output_tokens(context_limit):
    """Output tokens per reply when the user sets none: room for a file of code in one
    reply on large windows, without crowding the prompt out of small ones."""
    return min(8192, max(1024, context_limit // 16))


# Appended to a paper draft that the output limit or the deadline cut off.
CUT_DRAFT_NOTE = "\n\n> **This draft was cut off before the model finished.** Increase --max-output-tokens or --request-timeout and resume to regenerate it."
# Qwen3's soft switch: a user turn ending with it gets no reasoning, even when the server ignores
# chat_template_kwargs. Other models read it as two harmless words.
NO_THINK = "/no_think"
# chat_template_kwargs that ask for no reasoning, or as little as the template allows. Qwen3's
# templates read enable_thinking; gpt-oss-style templates ignore it and read reasoning_effort.
# One served model reasoned 32K tokens with enable_thinking false and about 50 with effort low.
# Templates ignore the variables they do not use.
THINKING_OFF = {"enable_thinking": False, "reasoning_effort": "low"}


class Reply(str):
    """Model text that also records how the reply ended, and the reasoning the server returned
    beside it, where a tool call missing from the answer may be found. It behaves as a plain string."""

    def __new__(cls, text, finish_reason=None, output_tokens=0, reasoning=""):
        reply = super().__new__(cls, text)
        reply.finish_reason, reply.output_tokens, reply.reasoning = finish_reason, output_tokens, reasoning or ""
        return reply

    @property
    def truncated(self):
        """The model was still writing when the output limit or the deadline stopped it."""
        return self.finish_reason in ("length", "interrupted")


class LLM:
    def __init__(self, config, journal, http):
        self.config, self.journal, self.http = config, journal, http
        self.gate = asyncio.Semaphore(config.llm_concurrency)
        self.tokens = 0
        self.reserved = 0
        # 0 means "detect": detect_context_limit() replaces this before the run starts.
        self.context_limit = config.context_limit or DEFAULT_CONTEXT_LIMIT
        # Cautious, because JSON, URLs, and IDs tokenize worse than prose. Replaced by what
        # the server's own token counts show (see observe).
        self.chars_per_token = 3.0
        self.ratios = deque(maxlen=20)
        self.peak_prompt_tokens = 0
        self.trims = 0
        # Reasoning models can spend the whole output budget before answering.
        # Once seen, ask the server to skip reasoning for the rest of the session.
        self.disable_thinking = config.no_reasoning
        self.template_kwargs_supported = True
        # Set when the model reasons although the request switched thinking off: the server ignores
        # chat_template_kwargs, so requests also carry the /no_think soft switch.
        self.soft_switch = False
        self.misfiled_seen = False
        # Once the model answers a JSON request in prose, structured requests ask the server for
        # JSON output (response_format json_object), unless the server rejects it.
        self.json_mode = False
        self.json_mode_supported = True
        # Requests from agents with tools also list them in the OpenAI "tools" field, so a model that
        # calls tools in its own format is answered with tool_calls. Servers drop such a call when the
        # request lists no tools: the reply then has reasoning, no answer, and finish_reason "stop".
        # Off for the session once the server rejects the field.
        self.native_tools = config.native_tools
        self.dropped_seen = False
        # Streaming keeps bytes flowing, because some network paths stall silent
        # responses after a few seconds, and it preserves partial text.
        self.streaming = True
        # Hosted models may refuse what local servers expect: some take no temperature, and some call the reply's limit
        # max_completion_tokens. Learned from their error, for the rest of the session.
        self.takes_temperature, self.limit_field = True, "max_tokens"

    @property
    def max_output(self):
        """Output tokens per ordinary reply; 0 in the config means size it from the window."""
        return self.config.max_output_tokens or auto_output_tokens(self.context_limit)

    def output_cap(self):
        """The most output tokens a retry of a cut-off structured reply may ask for."""
        return max(self.output_budget(False), min(OUTPUT_CAP, self.context_limit // 4))

    def force_json(self, agent):
        """Ask the server for JSON output on structured requests from now on."""
        if not self.json_mode and self.json_mode_supported:
            self.json_mode = True
            self.journal.event(agent, "recovery", "The model answered a JSON request in prose; structured requests now ask the server "
                               "for JSON output (response_format json_object)")

    def thinking_off(self):
        """Whether requests ask the server to skip reasoning, by a switch it accepts."""
        return self.disable_thinking and (self.template_kwargs_supported or self.soft_switch)

    def request_seconds(self, output_tokens):
        """A long reply needs time to be generated: at least the configured timeout."""
        return max(self.config.request_timeout, output_tokens / MIN_TOKENS_PER_SECOND)

    def prompt_tokens(self, messages):
        return int(sum(len(m["content"]) for m in messages) / self.chars_per_token) + 4 * len(messages)

    def output_budget(self, final):
        # A paper needs more room than a single tool decision.
        wanted = max(self.max_output, 4096) if final else self.max_output
        return min(wanted, self.context_limit // 2)

    def session_ceiling(self, final):
        # Keep the last 20% of a session cap for synthesis.
        return self.config.max_tokens if final else int(self.config.max_tokens * .8)

    def prompt_chars(self, final=False):
        """Prompt characters one request can carry within the window and any session cap."""
        chars = (int(self.context_limit * WINDOW_USE) - self.output_budget(final)) * self.chars_per_token
        if self.config.max_tokens:
            left = self.session_ceiling(final) - self.tokens - self.reserved - self.max_output
            chars = min(chars, left * 4)
        return max(0, int(chars))

    def working_chars(self, share):
        """Prompt characters for `share` of the whole window (0.8 of 200K tokens is 160K), never
        more than one request can carry beside its reply."""
        return min(self.prompt_chars(), int(self.context_limit * share * self.chars_per_token))

    def fit(self, agent, messages, output_tokens):
        """Last line of defense: cut the longest messages so the request fits the window."""
        excess = self.prompt_tokens(messages) + output_tokens - int(self.context_limit * WINDOW_USE)
        if excess <= 0:
            return messages
        fitted = [dict(m) for m in messages]
        cut = int(excess * self.chars_per_token) + 1
        before = cut
        while cut > 0:
            longest = max((m for m in fitted if m["role"] != "system"), key=lambda m: len(m["content"]), default=None)
            # Keep enough of every message for it to still make sense.
            removable = len(longest["content"]) - 200 if longest else 0
            if removable <= 0:
                break
            taken = min(cut, removable)
            longest["content"] = longest["content"][:-(taken + len(CUT_MARK))] + CUT_MARK
            cut -= taken
        self.trims += 1
        self.journal.event(agent, "compaction", f"Cut {before - cut} prompt characters to fit the {self.context_limit}-token window")
        return fitted

    def headers(self):
        return {"Content-Type": "application/json", **({"Authorization": "Bearer " + os.environ["LOCAL_LLM_API_KEY"]} if os.getenv("LOCAL_LLM_API_KEY") else {})}

    async def detect_context_limit(self):
        """The served model's window in tokens, or None if the server will not say.

        vLLM lists max_model_len under /models. Gateways such as LiteLLM do not, but reject
        an impossible max_tokens before generating anything, naming the limit."""
        base = self.config.base_url.rstrip("/")
        try:
            data = await self.http.json(base + "/models", headers=self.headers())
            for item in data.get("data", []):
                if item.get("id") == self.config.model:
                    for key in MODEL_LIMIT_KEYS:
                        if isinstance(item.get(key), int) and item[key] > 0:
                            return item[key]
        except Exception:
            pass
        try:
            await self.http.json(base + "/chat/completions", headers=self.headers(), body={
                "model": self.config.model, "messages": [{"role": "user", "content": "Reply OK."}], "max_tokens": 10 ** 9, "stream": False})
        except HTTPError as error:
            if limit := REPORTED_LIMIT.search(str(error)):
                return int(limit[1])
        except Exception:
            pass
        return None

    def observe(self, messages, prompt_used):
        """Learn this model's characters per token from the server's own counts, so that
        "near the limit" means near the real limit. The lowest recent ratio, less 5%, is used."""
        chars = sum(len(m["content"]) for m in messages)
        if chars < 4000 or not prompt_used or prompt_used <= 0:
            return
        self.ratios.append(chars / prompt_used)
        self.chars_per_token = max(1.0, min(4.5, .95 * min(self.ratios)))

    def tighten(self, error, messages, output_tokens):
        """The server measured this prompt; trust that over the estimate from now on."""
        text = str(error)
        if limit := REPORTED_LIMIT.search(text):
            self.context_limit = min(self.context_limit, int(limit[1]))
        if measured := REPORTED_PROMPT.search(text):
            ratio = sum(len(m["content"]) for m in messages) / max(1, int(measured[1]))
            self.ratios.append(ratio)
            self.chars_per_token = max(1, min(self.chars_per_token, ratio))
        else:
            # The size is unknown, so assume this request has to shrink by a quarter.
            shrunk = int((self.prompt_tokens(messages) + output_tokens) * .75)
            self.context_limit = max(1000, min(self.context_limit, shrunk))

    async def chat(self, agent, messages, *, final=False, structured=False, tools=None):
        """One model reply as a Reply string.

        structured: the caller needs the whole reply (a JSON action or plan), so a reply cut
        off at the output limit is regenerated with more room instead of returned unusable.
        tools: the reply must be one of these tool calls; a call drafted in the reasoning of a
        reply with no answer text is used rather than thrown away."""
        async with self.gate:
            messages = self.fit(agent, messages, self.output_budget(final))
            estimate = sum(len(m["content"]) for m in messages) // 4 + self.max_output
            if self.config.max_tokens and self.tokens + self.reserved + estimate > self.session_ceiling(final):
                raise RuntimeError("LLM token budget exhausted; end research and synthesize")
            self.reserved += estimate
            try:
                self.journal.event(agent, "llm_request", f"Requesting {self.config.model}", messages=messages)
                return await self.generate(agent, messages, final, structured, tools)
            finally:
                self.reserved -= estimate

    async def generate(self, agent, messages, final, structured=False, tools=None):
        base_output = output_tokens = self.output_budget(final)
        diagnosis = "no response"
        partial = ""
        definitions = tool_definitions(tools, messages) if tools else []
        for attempt in range(3):
            listed = bool(definitions) and self.native_tools
            # Retries raise the output budget, which must not push past the window.
            room = (int(self.context_limit * WINDOW_USE) - self.prompt_tokens(messages)
                    - (int(len(json.dumps(definitions)) / self.chars_per_token) if listed else 0))
            max_tokens = max(1, min(output_tokens, room))
            body = {"model": self.config.model, "messages": soft_switched(messages) if self.soft_switch and self.disable_thinking else messages,
                    **({"temperature": self.config.temperature} if self.takes_temperature else {}), self.limit_field: max_tokens, "stream": self.streaming}
            # Whether this request wanted no reasoning, by the template switch or the soft switch.
            wanted_off = self.disable_thinking
            seconds = self.request_seconds(max_tokens)
            # Only pass a deadline when it is longer than the client's own.
            deadline = {"timeout": seconds} if seconds > self.config.request_timeout else {}
            if self.streaming:
                body["stream_options"] = {"include_usage": True}
            if self.disable_thinking and self.template_kwargs_supported:
                body["chat_template_kwargs"] = dict(THINKING_OFF)
            if listed:
                body["tools"] = definitions
            # JSON output mode would keep the model from answering with a tool call.
            elif structured and self.json_mode and self.json_mode_supported:
                body["response_format"] = {"type": "json_object"}
            try:
                data = await self.http.json(self.config.base_url.rstrip("/") + "/chat/completions", headers=self.headers(), body=body, **deadline)
            except HTTPError as e:
                self.journal.event(agent, "retry", str(e), attempt=attempt + 1)
                # An overlong prompt is also an HTTP 400, and removing request features
                # would not cure it, so check for it before dropping any of them.
                overflow = OVERFLOW.search(str(e))
                if overflow and attempt < 2:
                    self.tighten(e, messages, base_output)
                    # A smaller window can also shrink what is left for the reply.
                    base_output = output_tokens = min(output_tokens, self.output_budget(final))
                    messages = self.fit(agent, messages, base_output)
                    continue
                if not overflow and "HTTP 400" in str(e) and "max_completion_tokens" in str(e) and "max_tokens" in body:
                    self.limit_field = "max_completion_tokens"
                    continue
                if not overflow and "HTTP 400" in str(e) and "temperature" in body and re.search(r"\btemperature\b", str(e)):
                    self.takes_temperature = False
                    self.journal.event(agent, "recovery", "The server accepts no temperature for this model; leaving it out")
                    continue
                # Drop optional request features one at a time if the server rejects them.
                if not overflow and "HTTP 400" in str(e) and "tools" in body and re.search(r"\btools?\b|tool.choice|function", str(e), re.I):
                    self.drop_native_tools(agent, e)
                    continue
                if not overflow and "HTTP 400" in str(e) and "response_format" in body:
                    self.json_mode_supported = False
                    self.journal.event(agent, "recovery", "The server rejected response_format json_object; asking for JSON in the prompt only")
                    continue
                if not overflow and "HTTP 400" in str(e) and "chat_template_kwargs" in body:
                    self.template_kwargs_supported = False
                    continue
                if not overflow and "HTTP 400" in str(e) and self.streaming:
                    self.streaming = False
                    continue
                if not overflow and "HTTP 400" in str(e) and "tools" in body:
                    self.drop_native_tools(agent, e)
                    continue
                # Reasoning can outlast the request timeout, so retry without it.
                if "exceeded" in str(e) or "TimeoutError" in str(e):
                    self.disable_thinking = True
                if not e.retryable or attempt == 2:
                    if final and partial:
                        return self.accept(agent, partial, "interrupted", final, output_tokens)
                    raise
                await asyncio.sleep(max(e.retry_after, 2 ** attempt))
                continue
            choice = data["choices"][0]
            message, finish_reason = choice["message"], choice.get("finish_reason")
            # A native tool call is the answer, in place of any prose beside it ("Let me look first.").
            called = tool_call_text(message.get("tool_calls"))
            content = called or strip_reasoning(message.get("content"))
            if called and finish_reason == "tool_calls":
                finish_reason = "stop"
            usage = (data.get("usage") or {}).get("total_tokens")
            # Rejected replies still consumed server tokens, so count them too.
            self.tokens += int(usage) if isinstance(usage, (int, float)) and usage > 0 else sum(len(m["content"]) for m in messages) // 4 + len(content) // 4
            prompt_used = (data.get("usage") or {}).get("prompt_tokens")
            measured = isinstance(prompt_used, (int, float)) and prompt_used > 0
            self.peak_prompt_tokens = max(self.peak_prompt_tokens, int(prompt_used) if measured else self.prompt_tokens(messages))
            if measured:
                self.observe(messages, prompt_used)
            # Constrained decoding can emit nothing but whitespace until the limit: stop asking for it.
            if "response_format" in body and finish_reason == "length" and not content.strip() and attempt < 2:
                self.json_mode_supported = False
                self.journal.event(agent, "recovery", "JSON output mode produced only whitespace; asking for JSON in the prompt only")
                continue
            # A cut-off JSON action cannot be used, so give the model room to finish it.
            if content and structured and finish_reason == "length" and attempt < 2 and max_tokens < self.output_cap():
                grown = min(self.output_cap(), max_tokens * 2)
                self.journal.event(agent, "retry", f"Reply was cut off at the {max_tokens}-token output limit; retrying with {grown}", attempt=attempt + 1)
                output_tokens = grown
                continue
            if content and finish_reason == "interrupted" and attempt < 2:
                partial = max(partial, content, key=len)
                self.journal.event(agent, "retry", f"Reply was cut off after {len(content)} characters", attempt=attempt + 1)
                continue
            reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
            if content:
                return self.accept(agent, max(partial, content, key=len), finish_reason, final, max_tokens, reasoning)
            # With thinking off, anything filed as reasoning can only be the answer: some servers'
            # reasoning parsers file a whole reply there when thinking is off, or when the model
            # opens <think> and ends its turn without closing it. Asking again gets the same reply.
            misfiled = (reasoning or unwrap_reasoning(message.get("content"))).strip()
            # Output the server counted but did not return was a reply of its own, most likely a tool
            # call in the model's format: then the reasoning is only the thinking before it.
            dropped = unreturned_tokens(data)
            if misfiled and dropped > DROPPED_TOKENS and not self.dropped_seen:
                self.dropped_seen = True
                self.journal.event(agent, "recovery", f"The server counted {dropped} output tokens beyond the reasoning but returned no answer "
                                   "text: probably a tool call in the model's own format, which servers drop when a request lists "
                                   "no tools" + ("" if self.native_tools else " (this server rejected the tools field)")
                                   + "; the reasoning is not used as the answer")
            if misfiled and finish_reason == "stop" and self.thinking_off() and dropped <= DROPPED_TOKENS:
                if not self.misfiled_seen:
                    self.misfiled_seen = True
                    self.journal.event(agent, "recovery", "The server returned the model's answer as reasoning text, with no answer "
                                       "text; using it as the answer (the server's reasoning parser misfiles replies when thinking is off)")
                return self.accept(agent, misfiled, finish_reason, final, max_tokens)
            # The model reasoned until the output limit, but drafted its tool call on the way: run
            # it, rather than pay for the same reasoning again (67K-114K characters a reply in the
            # failed runs).
            if tools and (found := reasoning_actions(reasoning, tools)):
                self.journal.event(agent, "recovery", f"The reply had no answer text (finish_reason={finish_reason}), but its reasoning "
                                   f"drafted a {found[0]['tool']} call; running it")
                self.disable_thinking = True
                return self.accept(agent, json.dumps(found[0], ensure_ascii=False), "stop", final, max_tokens, reasoning)
            diagnosis = f"finish_reason={finish_reason}, reasoning_chars={len(reasoning)}, max_tokens={output_tokens}"
            # Reasoning that fills the output budget gains nothing from a larger budget: the next
            # request switches thinking off, and if the model reasons anyway, adds the soft switch.
            # Only when both were tried does a reply get more room.
            if finish_reason == "length" and reasoning and wanted_off and not self.soft_switch:
                self.soft_switch = True
                retry = f"the model reasoned although thinking was switched off, so requests now also end with {NO_THINK}"
                grow = False
            else:
                grow = finish_reason == "length" and (not reasoning or (wanted_off and self.soft_switch))
                retry = "retrying" + ("" if self.thinking_off() else " without reasoning") + (" and with more output tokens" if grow else "")
            self.journal.event(agent, "llm_retry", f"Unusable model reply ({diagnosis}); {retry}", attempt=attempt + 1, reasoning=reasoning[:500])
            self.disable_thinking = True
            if grow:
                output_tokens *= 2
        if final and partial:
            return self.accept(agent, partial, "interrupted", final, output_tokens)
        raise ValueError(f"Model returned empty/non-text content ({diagnosis})")

    def drop_native_tools(self, agent, error):
        self.native_tools = False
        self.journal.event(agent, "recovery", f"The server rejected the tools field ({str(error)[:160]}); "
                           "requests now ask for tool calls as JSON text only")

    def accept(self, agent, content, finish_reason, final, output_tokens=0, reasoning=""):
        if final and finish_reason in ("length", "interrupted"):
            content += CUT_DRAFT_NOTE
        self.journal.event(agent, "llm_response", "Received model response" + (" (cut off)" if finish_reason in ("length", "interrupted") else ""),
                           content=content, finish_reason=finish_reason, total_tokens=self.tokens)
        return Reply(content, finish_reason, output_tokens, reasoning)


# Output tokens a reply may count beyond its reasoning and answer text: the template's own markers
# (channel names, end tokens) took 6-8 on one served model; a dropped tool call took 45-50.
DROPPED_TOKENS = 16
# JSON types of tool arguments, by name, for tool definitions; the rest are strings.
ARG_TYPES = {"offset": {"type": "integer"}, "limit": {"type": "integer"}, "tail": {"type": "integer"},
             "timeout": {"type": "number"}, "seconds": {"type": "number"}, "target": {"type": "number"},
             "element": {"type": "integer"}, "submit": {"type": "boolean"}, "direction": {"type": "string", "enum": ["up", "down", "top", "bottom"]},
             "if_true": {"type": "number"}, "if_false": {"type": "number"}, "metrics": {"type": "object"},
             **{name: {"type": "array", "items": {"type": "string"}} for name in ("citations", "names", "sources")}}
# "- note(text: str, citations: list[str], quote: str = ""): save a finding ...", as tool lists in prompts
# read, or several tools sharing a line: "- search_web(query: str), fetch_page(url: str): look up ...".
TOOL_LINE = re.compile(r"^- ((?:\w+\([^()]*\)(?:, )?)+): (.+)$", re.M)


def tool_definitions(tools, messages=()):
    """OpenAI-style function definitions of `tools` (name: (required, optional) arguments, or just
    names), described as the tool list in the system prompt describes them. When the prompt lists
    tools, only those are defined: recall, say, is offered only with long-term memory on."""
    described = {}
    for message in messages:
        if message["role"] == "system":
            for signatures, text in TOOL_LINE.findall(message["content"]):
                for name in re.findall(r"(\w+)\(", signatures):
                    described.setdefault(name, f"{signatures}: {text}"[:500])
    definitions = []
    for name in (name for name in tools if not described or name in described):
        required, optional = tools[name] if isinstance(tools, dict) and tools[name] else ((), ())
        properties = {arg: dict(ARG_TYPES.get(arg, {"type": "string"})) for arg in (*required, *optional)}
        definitions.append({"type": "function", "function": {
            "name": name, "description": described.get(name, name.replace("_", " ")),
            "parameters": {"type": "object", "properties": properties, "required": list(required)}}})
    return definitions


def tool_call_text(calls):
    """Native tool calls from the server as agen1's action JSON (one object, or an array), or ""."""
    actions = []
    for call in calls if isinstance(calls, list) else []:
        function = call.get("function") if isinstance(call, dict) else None
        if not isinstance(function, dict) or not function.get("name"):
            continue
        arguments = function.get("arguments")
        if isinstance(arguments, str):
            try:
                arguments = DECODER.decode(arguments) if arguments.strip() else {}
            except json.JSONDecodeError:
                pass  # parse_actions reports the broken arguments to the model
        actions.append({"tool": function["name"], "args": {} if arguments is None else arguments})
    return json.dumps(actions[0] if len(actions) == 1 else actions, ensure_ascii=False) if actions else ""


def unreturned_tokens(data):
    """Output tokens the server counted beyond the reasoning in a reply with no answer text, or 0
    when it does not report both counts."""
    usage = data.get("usage") or {}
    output, reasoning = usage.get("completion_tokens"), (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
    if isinstance(output, int) and isinstance(reasoning, int) and reasoning > 0:
        return max(0, output - reasoning)
    return 0


def soft_switched(messages):
    """The messages with the /no_think soft switch ending the last user turn."""
    switched = [dict(m) for m in messages]
    for message in reversed(switched):
        if message["role"] == "user":
            if not message["content"].rstrip().endswith(NO_THINK):
                message["content"] = message["content"].rstrip() + "\n\n" + NO_THINK
            break
    return switched


JSON_START = re.compile(r"[\[{]")
# Models often put raw newlines and tabs inside JSON strings, especially file contents.
DECODER = json.JSONDecoder(strict=False)


def strip_reasoning(content):
    """Remove inline reasoning, including a block cut off by the output limit."""
    if not isinstance(content, str):
        return ""
    return re.sub(r"<think>.*?(</think>|\Z)", "", content, flags=re.S | re.I).strip()


def unwrap_reasoning(content):
    """The text inside inline reasoning tags, for a reply that has nothing outside them."""
    if not isinstance(content, str):
        return ""
    return re.sub(r"</?think>", "", content, flags=re.I).strip()


def extract_json(text, accept=lambda value: isinstance(value, dict), close=True):
    """Return the first acceptable JSON value, tolerating fences and surrounding prose.

    close: complete a reply whose JSON ends a bracket or two short, the model having ended its
    turn before the last "}" (4 of 5 code reviews from one served model did). Never a reply cut
    off at the output limit, whose last value may itself be incomplete."""
    close = close and not getattr(text, "truncated", False)
    text = strip_reasoning(text)
    position, unclosed = 0, None
    while match := JSON_START.search(text, position):
        try:
            value, position = DECODER.raw_decode(text, match.start())
        except json.JSONDecodeError as error:
            # The decoder reached the end of the reply still wanting more: brackets left open.
            if unclosed is None and text[error.pos:].strip() in ("", "```"):
                unclosed = text[match.start():error.pos]
            position = match.start() + 1
            continue
        if accept(value):
            return value
    if close and unclosed and (completed := closed_json(unclosed)) is not None and accept(completed):
        return completed
    raise ValueError("Reply contained no usable JSON")


def closed_json(fragment, most=2):
    """The JSON fragment decoded with the brackets it leaves open closed, or None: when it ends
    inside a string, closes a bracket it never opened, leaves more than `most` open, or still
    does not parse."""
    stack, in_string, escaped = [], False, False
    for char in fragment:
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
        elif char in "[{":
            stack.append("]" if char == "[" else "}")
        elif char in "]}" and (not stack or stack.pop() != char):
            return None
    if in_string or not 0 < len(stack) <= most:
        return None
    try:
        return DECODER.decode(fragment.rstrip() + "".join(reversed(stack)))
    except json.JSONDecodeError:
        return None


ACTION_FORMAT = 'Reply with one JSON object, for example {"tool":"search_web","args":{"query":"your search terms"}}'
# Where models put the tool name and its arguments, most common first.
TOOL_KEYS = ("tool", "name", "tool_name", "action", "function")
ARG_KEYS = ("args", "arguments", "parameters", "params", "input", "tool_input", "action_input")
# Arguments that are always text, even when they look like JSON (a file's content, say).
TEXT_ARGS = frozenset(("content", "old", "new", "text", "command", "query", "reason", "summary", "url", "path", "name"))
# Qwen3-Coder-style calls: <function=name><parameter=key>value</parameter></function>
XML_CALL = re.compile(r"<function=([\w.-]+)>(.*?)(?:</function>|\Z)", re.S)
XML_PARAMETER = re.compile(r"<parameter=([\w.-]+)>\n?(.*?)\n?(?:</parameter>|(?=<parameter=)|\Z)", re.S)


class ActionFormatError(ValueError):
    """A reply the agent loop could not turn into an action; the message says why."""


def is_action(value):
    return isinstance(value, dict) and any(isinstance(value.get(key), str) and value[key] for key in TOOL_KEYS)


def candidates(value, tools=None):
    """The action objects in a parsed JSON value, unwrapping OpenAI-style tool calls."""
    if isinstance(value, list):
        return [action for item in value for action in candidates(item, tools)]
    if not isinstance(value, dict):
        return []
    if isinstance(value.get("tool_calls"), list):
        return candidates(value["tool_calls"], tools)
    if isinstance(value.get("function"), dict):
        return candidates(value["function"], tools)
    if is_action(value):
        return [value]
    # {"shell": {"command": "ls"}}: the tool name as the only key.
    if tools and len(value) == 1:
        (name, args), = value.items()
        if name in tools and isinstance(args, dict):
            return [{"tool": name, "args": args}]
    return []


def normalize_action(item):
    """Accept the action shapes models really emit; arguments may sit beside "tool"."""
    if not is_action(item):
        raise ActionFormatError(ACTION_FORMAT)
    fields = dict(item)
    key = next(key for key in TOOL_KEYS if isinstance(fields.get(key), str) and fields[key])
    tool = fields.pop(key)
    name = next((name for name in ARG_KEYS if name in fields), None)
    args = fields.pop(name) if name else None
    # Wrapper fields of OpenAI-style tool calls are not arguments.
    if fields.get("type") == "function":
        del fields["type"]
    fields.pop("id", None)
    if isinstance(args, str):
        try:
            args = DECODER.decode(args) if args.strip() else {}
        except json.JSONDecodeError:
            raise ActionFormatError(f'"args" was a string that is not JSON. {ACTION_FORMAT}') from None
    args = {} if args is None else args
    if not isinstance(args, dict):
        raise ActionFormatError(f'"args" must be a JSON object. {ACTION_FORMAT}')
    return {"tool": tool.strip(), "args": {**fields, **args}}


def xml_value(name, text):
    if name in TEXT_ARGS:
        return text
    stripped = text.strip()
    if re.fullmatch(r"-?\d+", stripped):
        return int(stripped)
    if re.fullmatch(r"-?\d+\.\d*", stripped):
        return float(stripped)
    if stripped in ("true", "false"):
        return stripped == "true"
    if stripped[:1] in "[{":
        try:
            return DECODER.decode(stripped)
        except json.JSONDecodeError:
            pass
    return text


def xml_actions(text):
    return [{"tool": name, "args": {key: xml_value(key, value) for key, value in XML_PARAMETER.findall(body)}}
            for name, body in XML_CALL.findall(text)]


def has_json(text):
    """Whether a reply contains anything that starts like JSON."""
    return bool(JSON_START.search(strip_reasoning(text) or ""))


def diagnose(text):
    """Why a reply is not an action, in words that help the model write a usable one."""
    text = strip_reasoning(text)
    if not text:
        return "Your reply was empty."
    match = JSON_START.search(text)
    if not match:
        return f"Your reply contained no JSON; it began: {text[:120]!r}."
    try:
        value, _ = DECODER.raw_decode(text, match.start())
    except json.JSONDecodeError as error:
        return f"Your reply was not valid JSON ({error.msg} at line {error.lineno}, column {error.colno})."
    keys = list(value)[:6] if isinstance(value, dict) else []
    return f'Your JSON did not name a tool (keys: {", ".join(keys) or "none"}); put the tool name in "tool".'


# A backslash JSON does not allow, as in code ("\d", "\s", "\("), which makes a whole reply invalid.
BAD_ESCAPE = re.compile(r'\\(?!["\\/bfnrtu])')


def repaired_json(text):
    """The reply with the mistakes local models make most in JSON undone: invalid escapes in
    code or regexes, and trailing commas."""
    text = BAD_ESCAPE.sub(r"\\\\", strip_reasoning(text))
    return re.sub(r",(\s*[}\]])", r"\1", text)


def python_actions(text, tools=None):
    """Actions written as Python literals ({'tool': 'shell', 'args': {...}}, True, None)."""
    import ast
    found = []
    for match in re.finditer(r"\{", text):
        depth = 0
        for end in range(match.start(), len(text)):
            depth += {"{": 1, "}": -1}.get(text[end], 0)
            if depth == 0:
                try:
                    value = ast.literal_eval(text[match.start():end + 1])
                except (ValueError, SyntaxError, MemoryError, RecursionError):
                    break
                if found := candidates(value, tools):
                    return found
                break
    return found


def parse_actions(text, tools=None):
    """Return every action in a reply: a single object, an array of them, or tool-call markup.
    Invalid escapes, trailing commas, and Python-style literals are repaired before giving up.

    tools, when given, are the valid tool names, so {"shell": {...}} is understood too."""
    accept = lambda v: bool(candidates(v, tools))
    try:
        actions = candidates(extract_json(text, accept), tools)
    except ValueError:
        try:
            # repaired_json returns plain text, so pass on whether the reply was cut off.
            actions = candidates(extract_json(repaired_json(text), accept, close=not getattr(text, "truncated", False)), tools)
        except ValueError:
            actions = xml_actions(strip_reasoning(text)) or python_actions(strip_reasoning(text), tools)
        if not actions:
            raise ActionFormatError(f"{diagnose(text)} {ACTION_FORMAT}") from None
    return [normalize_action(item) for item in actions]


def reasoning_actions(text, tools):
    """The last tool call (one of `tools`) drafted in a reply's reasoning, as [action], or [].
    The last one, because reasoning ends with the call the model settled on."""
    if not isinstance(text, str) or not text.strip() or not tools:
        return []
    text = unwrap_reasoning(text)
    for source in (text, BAD_ESCAPE.sub(r"\\\\", text)):
        last, position = None, 0
        while match := JSON_START.search(source, position):
            try:
                value, position = DECODER.raw_decode(source, match.start())
            except json.JSONDecodeError:
                position = match.start() + 1
                continue
            for item in candidates(value, tools):
                try:
                    action = normalize_action(item)
                except ActionFormatError:
                    continue
                if action["tool"] in tools:
                    last = action
        if last:
            return [last]
    return []


def parse_action(text):
    return parse_actions(text)[0]

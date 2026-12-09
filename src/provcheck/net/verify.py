"""The VERIFY table: every external path, query field and response field the code reads.

Each row is one fact taken from public docs that has not been checked against a live endpoint,
with the fail-closed default used until it is. Modules import field names from here and never
spell them as literals (`tests/test_net.py` enforces it). Rows V1-V17 are the facts the docs
do not state.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class VerifyItem:
    id: str
    what: str
    default: str
    names: tuple[str, ...] = ()  # string literals the row owns (paths, query and response fields)


# --- paths and query fields -------------------------------------------------------------
BASE_URL = "https://openrouter.ai/api/v1"
SEG_MODELS = "models"
SEG_ENDPOINTS = "endpoints"
GENERATION_PATH = "/generation"
CHAT_PATH = "/chat/completions"
Q_ID = "id"
# --- catalogue (GET /models/{author}/{slug}/endpoints) ------------------------------------
F_DATA = "data"
F_CAT_ID = "id"  # data.id, the model the endpoints belong to
F_ENDPOINTS = "endpoints"  # same spelling as SEG_ENDPOINTS: one field, one path segment
F_ARCHITECTURE = "architecture"
F_TOKENIZER = "tokenizer"
F_TAG = "tag"
F_PROVIDER_NAME = "provider_name"
F_QUANTIZATION = "quantization"
F_SERVICE_TIER = "service_tier"
F_SUPPORTED_PARAMETERS = "supported_parameters"
F_STATUS = "status"
F_CONTEXT_LENGTH = "context_length"
F_MAX_PROMPT_TOKENS = "max_prompt_tokens"
F_MAX_COMPLETION_TOKENS = "max_completion_tokens"
F_PRICING = "pricing"
F_PRICE_PROMPT = "prompt"
F_PRICE_COMPLETION = "completion"
F_PRICE_REQUEST = "request"
F_PRICE_INTERNAL_REASONING = "internal_reasoning"
F_PRICE_CACHE_READ = "input_cache_read"
F_PRICE_CACHE_WRITE = "input_cache_write"
F_PRICE_CACHE_WRITE_1H = "input_cache_write_1h"
F_PRICE_DISCOUNT = "discount"
F_PRICE_IGNORED = (
    "image",
    "image_token",
    "image_output",
    "audio",
    "audio_output",
    "input_audio_cache",
    "web_search",
)
F_PRICE_OVERRIDES = "overrides"
F_UPTIME = "uptime_last_30m"
# --- chat response ------------------------------------------------------------------------
F_CHAT_ID = "id"  # the chat response id, which is also the generation id
F_MODEL = "model"
F_CHOICES = "choices"
F_MESSAGE = "message"
F_CONTENT = "content"  # also the request message field (`probe.shapes.render`)
F_FINISH_REASON = "finish_reason"
F_REASONING = "reasoning"  # also the request reasoning switch (`probe.shapes.wire_fields`)
F_REASONING_DETAILS = "reasoning_details"
F_PROMPT_TOKENS = "prompt_tokens"
F_COMPLETION_TOKENS = "completion_tokens"
F_USAGE = "usage"
F_COST = "cost"
F_COMPLETION_TOKENS_DETAILS = "completion_tokens_details"
F_REASONING_TOKENS = "reasoning_tokens"
# --- generation record (GET /generation?id=...) -------------------------------------------
F_GEN_DATA = "data"  # the generation body's wrapper object
F_GEN_ID = "id"
F_GEN_MODEL = "model"
F_GEN_PROVIDER_NAME = "provider_name"
F_GEN_SERVICE_TIER = "service_tier"
F_IS_BYOK = "is_byok"
F_TOTAL_COST = "total_cost"
F_NATIVE_TOKENS_PROMPT = "native_tokens_prompt"
F_NATIVE_TOKENS_COMPLETION = "native_tokens_completion"
F_PROVIDER_RESPONSES = "provider_responses"
F_ENDPOINT_ID = "endpoint_id"
F_ROUTED_SERVICE_TIER = "routed_service_tier"
# --- error body ---------------------------------------------------------------------------
F_ERROR = "error"
F_ERROR_CODE = "code"


def _v(id: str, what: str, default: str, *names: str) -> VerifyItem:
    return VerifyItem(id, what, default, names)


VERIFY: tuple[VerifyItem, ...] = (
    _v("path.base", "API base URL", "no request is sent elsewhere", BASE_URL),  # VERIFY: base
    _v(
        "path.endpoints",
        "GET /models/{author}/{slug}/endpoints, Bearer",
        "catalogue read only",
        SEG_MODELS,
        SEG_ENDPOINTS,
    ),  # VERIFY: path
    _v(
        "path.generation",
        "GET /generation?id=gen-...",
        "unresolved when unavailable",
        GENERATION_PATH,
    ),  # VERIFY: path
    _v("path.chat", "POST /chat/completions", "paid calls off", CHAT_PATH),  # VERIFY: path
    _v(
        "query.id", "generation query field: the chat response id", "unresolved", Q_ID
    ),  # VERIFY: query
    _v("cat.data", "catalogue envelope object", "unusable", F_DATA),  # VERIFY: field
    _v(
        "cat.architecture", "data.architecture", "tokenizer unverified", F_ARCHITECTURE
    ),  # VERIFY: field
    _v("cat.tokenizer", "data.architecture.tokenizer", "unprobeable", F_TOKENIZER),  # VERIFY: field
    _v(
        "cat.id", "data.id, the model the endpoints belong to", "refused", F_CAT_ID
    ),  # VERIFY: field
    _v("cat.tag", "endpoint tag", "unusable", F_TAG),  # VERIFY: field
    _v("cat.provider_name", "endpoint provider_name", "unusable", F_PROVIDER_NAME),  # VERIFY: field
    _v("cat.quantization", "endpoint quantization", "shown raw", F_QUANTIZATION),  # VERIFY: field
    _v(
        "cat.service_tier",
        "endpoint service_tier: null | flex | priority | ultrafast",
        "shown raw",
        F_SERVICE_TIER,
    ),  # VERIFY: field
    _v(
        "cat.supported_parameters",
        "endpoint supported_parameters",
        "unprobeable",
        F_SUPPORTED_PARAMETERS,
    ),  # VERIFY: field
    _v(
        "cat.status", "endpoint status integers", "diffed raw, never skips", F_STATUS
    ),  # VERIFY: field
    _v(
        "cat.context_length", "endpoint context_length", "unbounded", F_CONTEXT_LENGTH
    ),  # VERIFY: field
    _v(
        "cat.max_prompt_tokens", "endpoint max_prompt_tokens", "unbounded", F_MAX_PROMPT_TOKENS
    ),  # VERIFY: field
    _v(
        "cat.max_completion_tokens",
        "endpoint max_completion_tokens, nullable",
        "unprobeable",
        F_MAX_COMPLETION_TOKENS,
    ),  # VERIFY: field
    _v(
        "cat.pricing", "endpoint pricing object, USD per token as strings", "unbounded", F_PRICING
    ),  # VERIFY: field
    _v("cat.pricing.prompt", "pricing.prompt", "unbounded", F_PRICE_PROMPT),  # VERIFY: field
    _v(
        "cat.pricing.completion", "pricing.completion", "unbounded", F_PRICE_COMPLETION
    ),  # VERIFY: field
    _v(
        "cat.pricing.request",
        "pricing.request, optional",
        "unbounded when non-zero",
        F_PRICE_REQUEST,
    ),  # VERIFY: field
    _v(
        "cat.pricing.internal_reasoning",
        "pricing.internal_reasoning, optional",
        "unbounded when non-zero",
        F_PRICE_INTERNAL_REASONING,
    ),  # VERIFY: field
    _v(
        "cat.pricing.cache",
        "pricing cache keys, optional, no routing-time ceiling",
        "unbounded when non-zero",
        F_PRICE_CACHE_READ,
        F_PRICE_CACHE_WRITE,
        F_PRICE_CACHE_WRITE_1H,
    ),  # VERIFY: field
    _v(
        "cat.pricing.media",
        "pricing media and search keys, not billed by a text probe",
        "ignored, diffed raw",
        *F_PRICE_IGNORED,
    ),  # VERIFY: field
    _v(
        "cat.pricing.discount", "pricing.discount, a number", "unbounded", F_PRICE_DISCOUNT
    ),  # VERIFY: field
    _v(
        "cat.pricing.overrides", "pricing.overrides[]", "unbounded", F_PRICE_OVERRIDES
    ),  # VERIFY: field
    _v("cat.uptime", "endpoint uptime_last_30m", "shown raw", F_UPTIME),  # VERIFY: field
    _v(
        "chat.id", "chat response id, the generation id", "synthesised, no lookup", F_CHAT_ID
    ),  # VERIFY: field
    _v(
        "chat.model", "chat response model", "mismatch is unconfirmed (V13)", F_MODEL
    ),  # VERIFY: field
    _v(
        "chat.choices", "chat response choices[]", "aggregator error, unresolved", F_CHOICES
    ),  # VERIFY: field
    _v(
        "chat.message", "choices[0].message object", "aggregator error, unresolved", F_MESSAGE
    ),  # VERIFY: field
    _v("chat.content", "message.content, text", "no answer text", F_CONTENT),  # VERIFY: field
    _v(
        "chat.finish_reason", "choices[0].finish_reason", "not recorded", F_FINISH_REASON
    ),  # VERIFY: field
    _v(
        "chat.reasoning",
        "message.reasoning text and message.reasoning_details[]",
        "no reasoning text seen",
        F_REASONING,
        F_REASONING_DETAILS,
    ),  # VERIFY: field
    _v(
        "chat.usage.tokens",
        "usage.prompt_tokens and usage.completion_tokens",
        "unmeasurable",
        F_PROMPT_TOKENS,
        F_COMPLETION_TOKENS,
    ),  # VERIFY: field
    _v(
        "chat.usage", "chat response usage, always returned", "unmeasurable", F_USAGE
    ),  # VERIFY: field
    _v("chat.usage.cost", "usage.cost, credits", "never settles (V9)", F_COST),  # VERIFY: field
    _v(
        "chat.usage.details",
        "usage.completion_tokens_details",
        "unmeasurable",
        F_COMPLETION_TOKENS_DETAILS,
    ),  # VERIFY: field
    _v(
        "chat.usage.reasoning_tokens",
        "completion_tokens_details.reasoning_tokens",
        "unmeasurable",
        F_REASONING_TOKENS,
    ),  # VERIFY: field
    _v(
        "gen.data", "generation body wrapper object", "no record, unresolved", F_GEN_DATA
    ),  # VERIFY: field
    _v("gen.id", "generation record id", "unresolved", F_GEN_ID),  # VERIFY: field
    _v(
        "gen.model", "generation record model", "mismatch is unconfirmed (V13)", F_GEN_MODEL
    ),  # VERIFY: field
    _v(
        "gen.provider_name",
        "generation record provider_name (V11)",
        "unconfirmed, unresolved",
        F_GEN_PROVIDER_NAME,
    ),  # VERIFY: field
    _v(
        "gen.service_tier",
        "generation record service_tier: null vs absent (V12)",
        "unconfirmed, unresolved",
        F_GEN_SERVICE_TIER,
    ),  # VERIFY: field
    _v("gen.is_byok", "generation is_byok", "unconfirmed", F_IS_BYOK),  # VERIFY: field
    _v("gen.total_cost", "generation total_cost, USD", "unresolved", F_TOTAL_COST),  # VERIFY: field
    _v(
        "gen.native_tokens_prompt",
        "generation native_tokens_prompt",
        "not used",
        F_NATIVE_TOKENS_PROMPT,
    ),  # VERIFY: field
    _v(
        "gen.native_tokens_completion",
        "generation native_tokens_completion",
        "not used",
        F_NATIVE_TOKENS_COMPLETION,
    ),  # VERIFY: field
    _v(
        "gen.provider_responses",
        "generation provider_responses[]",
        "unconfirmed",
        F_PROVIDER_RESPONSES,
    ),  # VERIFY: field
    _v(
        "gen.endpoint_id", "provider_responses[].endpoint_id", "not used (V7)", F_ENDPOINT_ID
    ),  # VERIFY: field
    _v(
        "gen.routed_service_tier",
        "provider_responses[].routed_service_tier",
        "not used",
        F_ROUTED_SERVICE_TIER,
    ),  # VERIFY: field
    _v("err.error", "error body object", "no code shown", F_ERROR),  # VERIFY: field
    _v("err.code", "error.code, an integer", "no code shown", F_ERROR_CODE),  # VERIFY: field
    _v(
        "V1", "catalogue status meanings (0, -1, -2, -3, -5, -10)", "diffed raw, never used to skip"
    ),  # VERIFY: V1
    _v("V2", "catalogue tag equals the provider.order slug", "paid calls off"),  # VERIFY: V2
    _v("V3", "max_price unit", "paid calls off"),  # VERIFY: V3
    _v("V4", "provider.only accepts full tags", "not used"),  # VERIFY: V4
    _v("V5", "a variant slug routes to its tier children", "treated as yes"),  # VERIFY: V5
    _v("V6", "is_byok in chat usage", "read from the generation record only"),  # VERIFY: V6
    _v(
        "V7", "provider_responses[].endpoint_id matches a catalogue endpoint", "not used"
    ),  # VERIFY: V7
    _v("V8", "catalogue rate limits", "one GET per model, at least 1 s apart"),  # VERIFY: V8
    _v("V9", "usage.cost credits equal USD", "never settles"),  # VERIFY: V9
    _v("V10", "per-request BYOK off", "impossible"),  # VERIFY: V10
    _v(
        "V11", "generation provider_name uses the catalogue vocabulary", "paid calls off"
    ),  # VERIFY: V11
    _v(
        "V12", "generation service_tier: null vs absent vs a default word", "paid calls off"
    ),  # VERIFY: V12
    _v(
        "V13", "generation and response model equal the requested id", "mismatch is unconfirmed"
    ),  # VERIFY: V13
    _v("V14", "max_price wire type: number vs string", "paid calls off"),  # VERIFY: V14
    _v(
        "V15", "the JSON-schema response_format wrapper", "paid off for json_schema shapes"
    ),  # VERIFY: V15
    _v(
        "V16",
        "per-tokenizer upper bound on billable input incl. chat framing; the framing must also"
        " absorb the json_schema response_format envelope bytes",
        "paid calls off",
    ),  # VERIFY: V16
    _v("V17", "generation-record availability lag", "three tries, then unresolved"),  # VERIFY: V17
)

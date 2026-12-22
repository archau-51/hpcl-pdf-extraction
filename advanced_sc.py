import os
import re

from nltk.tokenize import sent_tokenize

import simple_sc  # noqa: F401  (makes sure NLTK's punkt_tab data is available)

# Small instruction-tuned LLM used for "Advanced Search". Override with the
# HPCL_LLM_MODEL env var (any Hugging Face causal chat model, or a local
# folder containing one), e.g. "Qwen/Qwen2.5-3B-Instruct" for better answers
# if you have the GPU memory.
DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"

# Max characters of document excerpts shown to the model per keyword. Keeps
# the prompt well inside the model's context window and generation fast.
MAX_CONTEXT_CHARS = 6000
MAX_NEW_TOKENS = 160
NOT_FOUND = "Not mentioned in the document."

# Building the model is slow (and downloads weights on first use), so it's
# loaded lazily, once per process, and reused for every keyword/request.
_model = None
_tokenizer = None


def model_loaded():
    """True once the LLM has been loaded into memory in this process."""
    return _model is not None


def _model_name():
    return os.environ.get("HPCL_LLM_MODEL", DEFAULT_MODEL)


def _load_model():
    global _model, _tokenizer
    if _model is None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        name = _model_name()
        _tokenizer = AutoTokenizer.from_pretrained(name)
        if torch.cuda.is_available():
            _model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16).to("cuda")
        else:
            _model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)
        _model.eval()
    return _tokenizer, _model


def build_context(text, keyword, max_chars=MAX_CONTEXT_CHARS):
    """Return the parts of `text` relevant to `keyword`.

    Picks every sentence that mentions the keyword plus one sentence of
    surrounding context on each side, in document order, up to `max_chars`.
    Returns "" if the keyword never appears.
    """
    sentences = sent_tokenize(text)
    kw = keyword.lower()
    hits = {i for i, s in enumerate(sentences) if kw in s.lower()}
    if not hits:
        return ""
    wanted = sorted({j for i in hits for j in (i - 1, i, i + 1) if 0 <= j < len(sentences)})

    parts, used, prev = [], 0, None
    for i in wanted:
        s = re.sub(r"\s+", " ", sentences[i]).strip()
        if not s:
            continue
        if used + len(s) > max_chars:
            break
        # Mark gaps so the model doesn't read unrelated passages as adjacent.
        parts.append(("... " if prev is not None and i != prev + 1 else "") + s)
        used += len(s)
        prev = i
    return "\n".join(parts)


def _generate(messages):
    import torch

    tokenizer, model = _load_model()
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def adv_extract(text, keyword):
    """
    Ask a small local LLM what the document says about `keyword`.

    The model only sees the passages that mention the keyword (see
    build_context), and is told to answer from them alone.

    Args:
        text (str): The document text.
        keyword (str): The keyword to ask about.

    Returns:
        str: A short answer, or NOT_FOUND if the keyword isn't in the text.
    """
    context = build_context(text, keyword)
    if not context:
        return NOT_FOUND
    messages = [
        {
            "role": "system",
            "content": (
                "You answer questions about a document using only the excerpts provided. "
                "Be concise (one to three sentences) and include specific figures, units and "
                f"dates when present. If the excerpts do not answer the question, reply exactly: {NOT_FOUND}"
            ),
        },
        {
            "role": "user",
            "content": f"Document excerpts:\n{context}\n\nQuestion: What does the document say about \"{keyword}\"?",
        },
    ]
    return _generate(messages) or NOT_FOUND

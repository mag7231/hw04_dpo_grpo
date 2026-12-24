"""Общий промпт, загрузка Qwen и генерация ответов для ДЗ 4."""
import argparse
import json
from pathlib import Path

from score import extract_answer

MODEL = "Qwen/Qwen3.5-0.8B"
REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
LIMIT = 256
BATCH = 16
INSTRUCTION = (
    "Solve the math problem using a few short calculations. Show one calculation per line. "
    "End with a separate line in the exact format #### <number>. "
    "Replace <number> with the final numeric answer only, without units or currency. "
    "Do not use LaTeX or boxed answers."
)


def read_rows(path):
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"{path} пуст или содержит повторяющиеся id")
    return rows


def write_rows(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=f)


def tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(MODEL, revision=REVISION, padding_side="left")


def prompt(tok, question):
    messages = [
        {"role": "system", "content": INSTRUCTION},
        {"role": "user", "content": question},
    ]
    return tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def load_model(adapter="none"):
    import torch
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.float32)
    if adapter != "none":
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter))
    return model.to("cuda" if torch.cuda.is_available() else "cpu")


def generate(model, tok, prompts, samples=1):
    """Жадный ответ или группа независимых сэмплов для сбора пар."""
    import torch
    from transformers import GenerationConfig

    inputs = tok(prompts, padding=True, add_special_tokens=False, return_tensors="pt")
    inputs = inputs.to(model.device)
    sampling = dict(temperature=0.8, top_p=0.95, top_k=0) if samples > 1 else {}
    config = GenerationConfig(
        max_new_tokens=LIMIT, do_sample=samples > 1, num_beams=1,
        num_return_sequences=samples, use_cache=True, disable_compile=True,
        pad_token_id=tok.pad_token_id, eos_token_id=[tok.eos_token_id, tok.pad_token_id],
        **sampling,
    )
    model.eval()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=model.device.type == "cuda"):
        output = model.generate(
            input_ids=inputs.input_ids, attention_mask=inputs.attention_mask,
            generation_config=config,
        )
    ids = output[:, inputs.input_ids.shape[1]:].cpu()
    return tok.batch_decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)


def predict(adapter, source, output):
    from tqdm.auto import tqdm

    rows = read_rows(source)
    tok = tokenizer()
    model = load_model(adapter)
    answers = []
    for i in tqdm(range(0, len(rows), BATCH), desc=Path(output).stem):
        batch = rows[i:i + BATCH]
        texts = generate(model, tok, [prompt(tok, r["question"]) for r in batch])
        for r, text in zip(batch, texts, strict=True):
            answers.append({"id": r["id"], "text": text, "answer": extract_answer(text)})
    write_rows(output, answers)
    share = sum(a["answer"] is not None for a in answers) / len(rows)
    print(f"{output} — {len(rows)} ответов, с числом после #### {share:.2%}")
    return answers


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", required=True, help="none, каталог LoRA или ID на Hugging Face")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    predict(args.adapter, args.input, args.output)

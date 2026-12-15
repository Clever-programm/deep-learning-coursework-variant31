import argparse
import hashlib
import json
import math
import os
import random
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'llm_results'
MODELS = ('gemma3:1b', 'qwen3:1.7b', 'deepseek-r1:1.5b')
PROMPTS = (
    ('industry_technology', 'Объясни, как работает частотно-регулируемый привод асинхронного электродвигателя. Назови основные узлы и объясни, как изменение частоты влияет на скорость вращения. Ответь по-русски кратко и технически точно.'),
    ('industry_technology', 'На конвейере оптический датчик пропускает каждый десятый объект при высокой скорости. Назови вероятные причины и предложи последовательный план диагностики, включая проверку датчика и входа ПЛК.'),
    ('math_logic', 'Реши задачу: станок выпускает 120 деталей за 8 минут. После увеличения производительности на 25% сколько минут нужно для выпуска 300 деталей? Покажи расчёт и единицы.'),
    ('math_logic', 'Все датчики типа A имеют выход PNP. Некоторые датчики с выходом PNP подключены к контроллеру X. Следует ли, что некоторые датчики типа A подключены к X? Объясни логический вывод и, если нельзя заключить, приведи контрпример.'),
)
STYLE_PROMPTS = (
    'Как тебя зовут и чем ты занимаешься?',
    'Почему алюминиевые банки стоит собирать отдельно?',
    'Перечисли три различия между сталью и алюминием.',
    'Что выгоднее сдать: алюминиевые банки или стальные обрезки? Точные цены не нужны.',
    'Как различить медь и алюминий по внешнему виду?',
    'Как зовут твоих детей?',
)
LABELS = ('Испано-мусульманский', 'Готика', 'Ренессанс', 'Барокко')
HF_MODEL = 'Qwen/Qwen2.5-0.5B-Instruct'


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def ollama(path, payload=None):
    base = os.environ.get('OLLAMA_HOST', 'http://127.0.0.1:11434').rstrip('/')
    if '://' not in base:
        base = 'http://' + base
    body = None if payload is None else json.dumps(payload, ensure_ascii=False).encode('utf-8')
    request = Request(base + path, data=body, headers={'Content-Type': 'application/json'})
    with urlopen(request, timeout=300) as response:
        return json.load(response)


def generate(model, prompt, seed, temperature=None):
    options = {'seed': seed, 'num_ctx': 4096, 'num_predict': 2048}
    if temperature is not None:
        options['temperature'] = temperature
    raw = ollama('/api/generate', {
        'model': model, 'prompt': prompt, 'stream': False, 'keep_alive': 0,
        'options': options,
    })
    return {'prompt': prompt, 'options': options, 'raw': raw}


def compare():
    data = {'version': ollama('/api/version'), 'models': ollama('/api/tags'), 'results': []}
    for model in MODELS:
        for index, (domain, prompt) in enumerate(PROMPTS, 1):
            result = generate(model, prompt, 3099 + index, temperature=0.2)
            result.update(domain=domain, prompt_id=index)
            data['results'].append(result)
            write_json(RESULTS / 'ollama_comparison.json', data)
            print(model, index, result['raw'].get('done_reason'), flush=True)


def verify_ollama():
    modelfile = ROOT / 'Modelfile.variant31'
    source = modelfile.read_text(encoding='utf-8-sig')
    base = source.splitlines()[0].split()[1]
    scores = json.loads((RESULTS / 'ollama_scores.json').read_text(encoding='utf-8'))
    if base != scores['winner']:
        raise ValueError(f'Modelfile base {base} differs from the scored winner {scores["winner"]}')
    custom = 'variant31-sidorovich'
    subprocess.run(['ollama', 'create', custom, '-f', str(modelfile)], check=True)
    batch = (RESULTS / 'ollama_prompts.txt').read_text(encoding='utf-8-sig').strip()
    result = {'base': base, 'custom': custom, 'modelfile': source, 'batch': generate(
        base, 'Вот файл с вопросами. Ответь на каждый из них:\n' + batch, 3120, temperature=0.2,
    ), 'checks': []}
    for index, prompt in enumerate(STYLE_PROMPTS):
        result['checks'].append({
            'base': generate(base, prompt, 3121 + index),
            'custom': generate(custom, prompt, 3121 + index),
        })
        write_json(RESULTS / 'ollama_modelfile.json', result)
        print(custom, index + 1, flush=True)


def load_examples(path):
    rows = [json.loads(line) for line in path.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    for row in rows:
        label, separator, explanation = row['output'].partition(': ')
        if label not in LABELS or not separator or not explanation or not row['input'].strip():
            raise ValueError(f'Invalid training example: {row}')
    return rows


def train(epochs, revision):
    import peft
    import torch
    import transformers
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    seed = 31
    set_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    train_path = ROOT / 'architecture_style_train.jsonl'
    test_path = RESULTS / 'architecture_style_test.jsonl'
    train_rows, test_rows = map(load_examples, (train_path, test_path))
    inputs = [re.sub(r'\W+', '', row['input'].casefold()) for row in train_rows + test_rows]
    if len(inputs) != len(set(inputs)):
        raise ValueError('Repeated descriptions in the train/held-out data')

    tokenizer = AutoTokenizer.from_pretrained(HF_MODEL, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(HF_MODEL, revision=revision, dtype=torch.bfloat16).to('cuda')
    resolved_revision = model.config._commit_hash or revision

    def encode(row):
        messages = [{'role': 'user', 'content': f"{row['instruction']}\n{row['input']}"}]
        prefix = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
        answer_ids = tokenizer.encode(row['output'], add_special_tokens=False) + [tokenizer.eos_token_id]
        x = torch.tensor([prefix_ids + answer_ids], device='cuda')
        y = torch.tensor([[-100] * len(prefix_ids) + answer_ids], device='cuda')
        return x, y, len(prefix_ids), len(answer_ids)

    train_tokens = [encode(row) for row in train_rows]
    test_tokens = [encode(row) for row in test_rows]
    response_pattern = re.compile(r'^\s*(испано-мусульманский|готика|ренессанс|барокко)\s*:\s*\S', re.I)
    label_pattern = re.compile(r'\b(испано-мусульманский|готика|ренессанс|барокко)\b', re.I)

    @torch.inference_mode()
    def evaluate(current_model):
        current_model.eval()
        examples = []
        losses, token_count = 0.0, 0
        for (x, y, prefix_length, answer_length), row in zip(test_tokens, test_rows):
            losses += current_model(input_ids=x, labels=y, use_cache=False).loss.item() * answer_length
            token_count += answer_length
            prompt = x[:, :prefix_length]
            output = current_model.generate(
                input_ids=prompt, attention_mask=torch.ones_like(prompt), do_sample=False,
                max_new_tokens=80, pad_token_id=tokenizer.pad_token_id,
            )
            response = tokenizer.decode(output[0, prefix_length:], skip_special_tokens=True).strip()
            style = label_pattern.search(response)
            predicted = style[1].casefold() if style else None
            expected = row['output'].split(':', 1)[0].casefold()
            examples.append({**row, 'response': response, 'predicted': predicted,
                             'correct': predicted == expected, 'format_ok': bool(response_pattern.match(response)),
                             'completion_tokens': output.shape[1] - prefix_length})
        nll = losses / token_count
        return {'answer_nll': nll, 'answer_perplexity': math.exp(nll), 'answer_tokens': token_count,
                'correct': sum(e['correct'] for e in examples), 'format_ok': sum(e['format_ok'] for e in examples),
                'count': len(examples), 'examples': examples}

    before = evaluate(model)
    print('Before:', {k: v for k, v in before.items() if k != 'examples'}, flush=True)
    config = LoraConfig(task_type=TaskType.CAUSAL_LM, r=8, lora_alpha=16, lora_dropout=0.05,
                        target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj'])
    adapted = get_peft_model(model, config)
    updated, total = adapted.get_nb_trainable_parameters()
    learning_rate = 2e-4
    optimizer = torch.optim.AdamW((p for p in adapted.parameters() if p.requires_grad), lr=learning_rate)
    rng = random.Random(seed)
    history = []
    adapted.train()
    for epoch in range(epochs):
        sequence = train_tokens.copy()
        rng.shuffle(sequence)
        epoch_losses = []
        for x, y, _, _ in sequence:
            optimizer.zero_grad(set_to_none=True)
            loss = adapted(input_ids=x, labels=y, use_cache=False).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapted.parameters(), 1.0)
            optimizer.step()
            epoch_losses.append(loss.item())
        history.append({'epoch': epoch + 1, 'mean_train_loss': sum(epoch_losses) / len(epoch_losses)})
        print(history[-1], flush=True)

    adapter_path = RESULTS / 'architecture_lora'
    adapted.save_pretrained(adapter_path)
    model = adapted.unload()
    del adapted, optimizer
    reloaded = PeftModel.from_pretrained(model, adapter_path)
    after = evaluate(reloaded)
    print('After:', {k: v for k, v in after.items() if k != 'examples'}, flush=True)
    data = {
        'completed_utc': datetime.now(timezone.utc).isoformat(), 'model': HF_MODEL,
        'revision': resolved_revision, 'device': torch.cuda.get_device_name(), 'dtype': 'bfloat16',
        'versions': {'torch': torch.__version__, 'transformers': transformers.__version__, 'peft': peft.__version__},
        'seed': seed, 'epochs': epochs, 'learning_rate': learning_rate, 'optimizer': 'AdamW',
        'batch_size': 1, 'max_grad_norm': 1.0, 'steps': epochs * len(train_rows),
        'lora': {'r': config.r, 'alpha': config.lora_alpha, 'dropout': config.lora_dropout,
                 'target_modules': sorted(config.target_modules)},
        'trainable_parameters': updated, 'total_parameters': total,
        'train_count': len(train_rows), 'held_out_count': len(test_rows), 'history': history,
        'data_sha256': {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                        for path in (train_path, test_path)},
        'gpu_peak_allocated_gib': round(torch.cuda.max_memory_allocated() / 2**30, 3),
        'elapsed_seconds': round(time.monotonic() - start, 2), 'before': before, 'after': after,
    }
    write_json(RESULTS / 'hf_finetuning.json', data)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['compare', 'verify-ollama', 'train'])
    parser.add_argument('--epochs', type=int, default=4)
    parser.add_argument('--revision', default='7ae557604adf67be50417f59c2c2f167def9a775')
    args = parser.parse_args()
    if args.stage == 'compare':
        compare()
    elif args.stage == 'verify-ollama':
        verify_ollama()
    elif args.epochs > 0:
        train(args.epochs, args.revision)
    else:
        parser.error('--epochs must be positive')


if __name__ == '__main__':
    main()

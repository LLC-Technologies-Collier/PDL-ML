#!/usr/bin/env python3
"""Benchmark a chat server that has the OpenAI API.

Measures the time to the first token and the writing speed at several prompt
sizes, a follow-up question that can reuse the prompt, and two requests at once.
Then runs Perl tasks and checks what the generated code prints. Needs only the
Python standard library, and perl.

The generated code is executed. As root it runs as the user "nobody"; otherwise
it runs as you, so use a computer where that does not matter.

One try per task is too noisy to rank servers. To compare quality, use
--repeat 12 or more, and the same --parallel for each server.
"""
import argparse
import json
import os
import random
import re
import subprocess
import tempfile
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('base_url', help='for example http://127.0.0.1:8080/v1')
parser.add_argument('model')
parser.add_argument('--sizes', default='500,12000,50000,120000',
                    help='approximate prompt sizes in tokens; an empty value skips the speed tests')
parser.add_argument('--repeat', type=int, default=1,
                    help='tries per task; more than 1 uses temperature 0.7 and seeds 1 to N')
parser.add_argument('--parallel', type=int, default=2, help='tries that run at the same time')
parser.add_argument('--no-thinking', action='store_true', help='ask reasoning models to answer directly')
parser.add_argument('--show-failures', action='store_true', help='print the first failing answer for each task')
args = parser.parse_args()
key = os.environ.get('OPENAI_API_KEY', '')


def chat(messages, tokens, fixed=True, seed=0):
    body = dict(model=args.model, messages=messages, max_tokens=tokens, temperature=0, stream=True,
                stream_options={'include_usage': True})
    if seed:
        body.update(temperature=0.7, top_p=0.8, top_k=20, seed=seed)
    if fixed:
        body['ignore_eos'] = True
    if args.no_thinking:
        body['chat_template_kwargs'] = {'enable_thinking': False}
    request = urllib.request.Request(args.base_url.rstrip('/') + '/chat/completions', json.dumps(body).encode(),
                                     {'Content-Type': 'application/json', 'Authorization': 'Bearer ' + key})
    start, first, text, usage = time.perf_counter(), None, '', {}
    with urllib.request.urlopen(request, timeout=1800) as response:
        for line in response:
            if not line.startswith(b'data: ') or b'[DONE]' in line:
                continue
            data = json.loads(line[6:])
            usage = data.get('usage') or usage
            for choice in data.get('choices', []):
                if choice['delta'].get('content'):
                    first = first or time.perf_counter()
                    text += choice['delta']['content']
    end = time.perf_counter()
    first = first or end
    n = usage.get('completion_tokens', 0)
    return dict(text=text, prompt=usage.get('prompt_tokens', 0), ttft=first - start, out=n,
                rate=(n - 1) / (end - first) if n > 1 and end > first else 0, total=end - start)


rng = random.Random(time.time())
WORDS = 'server cable router packet switch socket kernel driver module buffer thread signal'.split()


def filler(tokens):
    """Random text, so that no run can reuse the prompt of an earlier one."""
    return ' '.join(f'{rng.choice(WORDS)}{rng.randrange(1000)}' for _ in range(int(tokens / 4.3)))


def speed(sizes):
    print(f'{"prompt":>8} {"first token":>12} {"reading":>10} {"writing":>9}   follow-up first token')
    for size in sizes:
        try:
            messages = [{'role': 'user', 'content': filler(size) + '\nDescribe how TCP works, in detail.'}]
            a = chat(messages, 200)
            messages += [{'role': 'assistant', 'content': a['text']}, {'role': 'user', 'content': 'Now UDP.'}]
            b = chat(messages, 200)
            print(f'{a["prompt"]:>8} {a["ttft"]:>10.2f} s {a["prompt"] / a["ttft"]:>8.0f}/s {a["rate"]:>7.1f}/s'
                  f'   {b["ttft"]:.2f} s', flush=True)
        except Exception as error:  # a size that is too large should not stop the others
            print(f'{size:>8} no result: {error} {getattr(error, "read", lambda: b"")()[:300]}', flush=True)
    results = []
    prompts = [[{'role': 'user', 'content': filler(12000) + '\nDescribe how TCP works.'}] for _ in range(2)]
    threads = [threading.Thread(target=lambda p=p: results.append(chat(p, 300))) for p in prompts]
    start = time.perf_counter()
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    print(f'two at once, 12k prompts: {", ".join("%.1f/s" % r["rate"] for r in results)} writing, '
          f'both done in {time.perf_counter() - start:.1f} s')


# name: (request, code that prints a result, the right result)
TASKS = {
    'roman': (
        'Write a Perl sub to_roman($n) for 1..3999.',
        "print join ',', map { to_roman($_) } 4, 9, 14, 1994, 3999;",
        'IV,IX,XIV,MCMXCIV,MMMCMXCIX'),
    'intervals': (
        'Write a Perl sub merge_intervals(@list) taking array refs [start,end] and returning merged overlapping or '
        'touching ones, sorted, as array refs.',
        "print join ' ', map { \"$_->[0]-$_->[1]\" } merge_intervals([6,8],[1,3],[2,4],[8,9],[20,21]);",
        '1-4 6-9 20-21'),
    'csv': (
        'Write a Perl sub parse_csv_line($line) returning the list of fields. Handle quoted fields, embedded commas, '
        'and doubled quotes. Use no modules.',
        "print join '|', parse_csv_line('a,\"b,c\",\"say \"\"hi\"\"\",,e');",
        'a|b,c|say "hi"||e'),
    'topo': (
        'Write a Perl sub topo_sort($deps) where $deps maps a name to an array ref of names it depends on. Return a '
        'list with dependencies first, choosing alphabetically among ready names. Die with "cycle" if there is one.',
        "print join ',', topo_sort({app=>['lib','log'],lib=>['core'],log=>['core'],core=>[]}); "
        "eval { topo_sort({a=>['b'],b=>['a']}) }; print $@ =~ /cycle/ ? ' ok' : ' no';",
        'core,lib,log,app ok'),
    'cidr': (
        'Write a Perl sub in_cidr($ip, $cidr) returning 1 if the IPv4 address is in the network, else 0. Use no '
        'modules.',
        "print join ',', in_cidr('10.1.2.3','10.0.0.0/8'), in_cidr('11.0.0.1','10.0.0.0/8'), "
        "in_cidr('1.2.3.4','0.0.0.0/0'), in_cidr('192.168.1.129','192.168.1.128/25');",
        '1,0,1,1'),
    'lru': (
        'Write a Perl package LRU with new($capacity), get($key) returning undef if missing, and set($key,$value), '
        'evicting the least recently used key. get counts as use.',
        "my $c = LRU->new(2); $c->set(a=>1); $c->set(b=>2); $c->get('a'); $c->set(c=>3); "
        "print join ',', map { $c->get($_) // 'x' } qw(a b c);",
        '1,x,3'),
}
DROP = ['setpriv', '--reuid=65534', '--regid=65534', '--clear-groups'] if os.geteuid() == 0 else []


def attempt(request, check, seed):
    answer = chat([{'role': 'user', 'content': request + ' Reply with only one Perl code block, with no example '
                    'usage.'}], 1500, fixed=False, seed=seed)
    code = '\n'.join(re.findall(r'```(?:perl)?\n(.*?)```', answer['text'], re.S)) or answer['text']
    with tempfile.TemporaryFile('w+') as script:
        script.write(code + '\npackage main;\n' + check + '\n')
        script.seek(0)
        try:
            run = subprocess.run(DROP + ['perl', '-'], stdin=script, capture_output=True, text=True, timeout=10, cwd='/')
            got = run.stdout.strip() or 'error: ' + run.stderr.strip()
        except subprocess.TimeoutExpired:
            got = 'timeout'
    return answer, code, got


def coding():
    right, seconds = 0, 0
    for name, (request, check, want) in TASKS.items():
        seeds = range(1, args.repeat + 1) if args.repeat > 1 else [0]
        with ThreadPoolExecutor(args.parallel) as pool:
            results = list(pool.map(lambda seed: attempt(request, check, seed), seeds))
        wrong = [(code, got) for _, code, got in results if got != want]
        right += len(results) - len(wrong)
        seconds += sum(answer['total'] for answer, _, _ in results)
        print(f'  {name}: {len(results) - len(wrong)}/{len(results)} '
              + '; '.join(sorted({repr(got[:70]) for _, got in wrong}))[:300], flush=True)
        if wrong and args.show_failures:
            print('    ----\n    ' + wrong[0][0].replace('\n', '\n    ') + '\n    ----', flush=True)
    print(f'coding: {right}/{len(TASKS) * max(args.repeat, 1)} in {seconds:.0f} s')


chat([{'role': 'user', 'content': 'hello'}], 32)  # warm up
sizes = [int(n) for n in args.sizes.split(',') if n]
if sizes:
    speed(sizes)
coding()

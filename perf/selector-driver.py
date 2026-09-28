#!/usr/bin/env python3
import concurrent.futures
import hashlib
import json
import os
import sys
import urllib.request

port, output = sys.argv[1:]
raw = open(os.environ.get('PROMPT', '/Users/troff/play/benchprompt.txt')).read().strip()
prompt = '<|im_start|>user\n' + raw + '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'

def request(index, temperature):
    body = dict(prompt=prompt, n_predict=int(os.environ.get('NPRED', '96')), temperature=temperature,
                seed=12345, cache_prompt=False, return_tokens=True)
    if os.environ.get('SUITE') == 'mixed':
        body['id_slot'] = index
    req = urllib.request.Request('http://127.0.0.1:' + port + '/completion',
                                 json.dumps(body).encode(), {'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=900) as response:
        d = json.load(response)
    if 'error' in d:
        raise RuntimeError(d['error'])
    d['_case'] = dict(index=index, temperature=temperature, requested_slot=body.get('id_slot'),
        token_sha256=hashlib.sha256(json.dumps(d.get('tokens', [])).encode()).hexdigest(),
        text_sha256=hashlib.sha256(d.get('content', '').encode()).hexdigest())
    return d

suite = os.environ.get('SUITE', 'single')
if suite == 'switch':
    result = [request(i, t) for i, t in enumerate([0, 0.7, 0])]
elif suite == 'mixed':
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        result = list(pool.map(lambda item: request(*item), enumerate([0, 0.7])))
else:
    result = [request(0, 0)]
with open(output, 'w') as f:
    json.dump(result, f, indent=2)
for d in result:
    print(json.dumps({'case': d['_case'], 'timings': d.get('timings')}))

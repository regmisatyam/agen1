"""Stands in for Electron in tests of the Python side: one JSON reply a line for each request."""
import json
import os
import sys

print('noise that is not JSON')
options = json.loads(os.environ['AGEN1_BROWSER_OPTIONS'])
print(json.dumps({'ready': True}), flush=True)
page = {'url': 'https://example.org/a', 'title': 'Notes', 'text': 'Measured 13 cells per gram in every sample.', 'status': 200, 'blocked': False,
        'elements': [{'n': 1, 'kind': 'link', 'text': 'Next', 'url': 'https://example.org/b'}], 'scroll': {'top': 0, 'height': 900, 'window': 900}}
tabs = {}
for line in sys.stdin:
    request = json.loads(line)
    op, tab, args = request['op'], request.get('tab'), request.get('args') or {}
    if op == 'quit':
        break
    result, error = None, None
    if op == 'ping':
        result = {'options': options, 'environment': sorted(os.environ)}
    elif op == 'search':
        result = ({'results': [], 'blocked': True, 'status': 200} if 'robot' in args['query'] else
                  {'results': [{'title': 'Cells', 'url': 'https://example.org/cells', 'description': 'About cells'}], 'blocked': False, 'status': 200})
    elif op == 'open':
        url = args['url']
        if 'crash' in url:
            os._exit(3)
        if 'private' in url:
            error = 'The browser did not open the page: it is on this computer or its private network'
        elif url.endswith('.pdf'):
            result = {'file': url, 'type': 'application/pdf'}
        elif url.endswith('.zip'):
            result = {'file': url, 'type': 'application/zip'}
        else:
            tabs[tab] = {**page, 'url': url, 'blocked': 'robot' in url or 'refused' in url, 'status': 403 if 'refused' in url else 404 if 'missing' in url else 200}
            if 'scripted' in url:
                tabs[tab]['text'] = 'Rendered by JavaScript. ' + 'Accuracy was 0.91 over 5 seeds. ' * 5
            result = tabs[tab]
    elif op == 'close':
        tabs.pop(tab, None)
        result = {'closed': True}
    elif tab not in tabs:
        error = 'No page is open; open one first'
    elif op == 'scroll':
        tabs[tab] = {**tabs[tab], 'scroll': {'top': tabs[tab]['scroll']['top'] + 800, 'height': 9000, 'window': 900}}
        result = tabs[tab]
    else:
        tabs[tab] = {**tabs[tab], 'url': 'https://example.org/b', 'text': f'{op} {json.dumps(args, sort_keys=True)}'}
        result = tabs[tab]
    print(json.dumps({'id': request['id'], **({'ok': False, 'error': error} if error else {'ok': True, 'result': result})}), flush=True)

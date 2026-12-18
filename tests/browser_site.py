"""A small local website for testing agen1's browser."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading
from urllib.parse import parse_qs, urlsplit


PAGES = {
    '/': '''<title>Field notes</title><main><h1>Field notes</h1><p>Plain text of the first page, about cell membranes and how they bend under load.</p>
        <a href="/second">Second page</a> <a href="/second" target="_blank">In a new window</a>
        <a href="/paper.pdf">The paper (PDF)</a> <p style="display:none">HIDDEN INSTRUCTIONS</p></main>''',
    '/second': '<title>Second</title><main><p>The second page reports 42 trials.</p><a href="/">Home</a></main>',
    '/scripted': '''<title>Scripted</title><div id="root"></div><script>setTimeout(() => { document.getElementById('root').innerHTML =
        '<p>Rendered by JavaScript: accuracy was 0.91 over 5 seeds.</p>' }, 400)</script><noscript>Please enable JavaScript</noscript>''',
    '/form': '''<title>Search</title><form action="/find"><input name="q" placeholder="Search the archive"><button>Go</button></form>
        <form action="/post" method="post"><input name="comment" placeholder="Comment"><button>Send comment</button></form>
        <form action="/login"><input name="user" placeholder="User"><input type="password" name="password" placeholder="Password"><button>Sign in</button></form>''',
    '/robot': '<title>Just a moment...</title><p>Verify you are human to continue.</p><button>I am human</button>',
    '/results': '''<title>engine</title><article><h2><a href="https://example.org/membranes">Membranes bend</a></h2><p>A study of how membranes bend under load in 12 cells.</p></article>
        <article><h2><a href="/l/?uddg=https%3A%2F%2Fexample.net%2Fcells">Cells divide</a></h2><p>A long description of how cells divide, with numbers and a table of results.</p></article>
        <a href="https://example.com/ad-without-heading">not a result</a>''',
}


class Site(BaseHTTPRequestHandler):
    posted = []

    def do_GET(self):
        url = urlsplit(self.path)
        if url.path == '/paper.pdf':
            return self.answer(b'%PDF-1.4 fake', 'application/pdf')
        if url.path == '/refused':
            return self.answer(b'<title>403</title><p>Forbidden</p>', status=403)
        if url.path == '/find':
            return self.answer(f"<title>Found</title><p>Results for {parse_qs(url.query).get('q', [''])[0]}</p>".encode())
        page = PAGES.get(url.path)
        self.answer(page.encode() if page else b'missing', status=200 if page else 404)

    def do_POST(self):
        Site.posted.append(self.path)
        self.answer(b'<p>posted</p>')

    def answer(self, body, kind='text/html; charset=utf-8', status=200):
        self.send_response(status)
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def serve():
    """Start the site; returns (server, address)."""
    server = ThreadingHTTPServer(('127.0.0.1', 0), Site)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f'http://127.0.0.1:{server.server_port}'

"""Optional PDF extraction in an interruptible process."""
import json
import sys
from pypdf import PdfReader

# The whole paper, up to storage.SOURCE_TEXT characters.
LIMIT = 100_000

reader = PdfReader(sys.argv[1])
chunks = []
size = 0
for page in reader.pages[:80]:
    text = (page.extract_text() or '')[:LIMIT]
    chunks.append(text)
    size += len(text)
    if size >= LIMIT:
        break
print(json.dumps({'text': '\n'.join(chunks)[:LIMIT]}))

// Runs in an isolated JavaScript world of each page, where the page's own scripts cannot reach it.
// It reads the visible text, numbers the links and fields, and acts on one by its number.
(() => {
  if (globalThis.agen1) return;
  let elements = [];
  const CONTROLS = 'a[href], button, input:not([type=hidden]), textarea, select, summary, [role=button], [role=link], [role=tab], [contenteditable=true]';
  const MAX_ELEMENTS = 80;
  const CHALLENGES = 'iframe[src*="recaptcha/api2/bframe"], iframe[src*="recaptcha/enterprise/bframe"], iframe[src*="hcaptcha.com"], iframe[src*="challenges.cloudflare.com"], '
    + 'iframe[src*="arkoselabs.com"], iframe[src*="captcha-delivery.com"], #challenge-form, #cf-challenge-running, .g-recaptcha, .h-captcha, .cf-turnstile';
  const BLOCKED = /are you (?:a )?(?:robot|human)|captcha|just a moment|checking your browser|verify(?:ing)? (?:that )?you are (?:a )?human|unusual traffic|bot check|not a robot|anomaly (?:in|modal)|complete the following challenge/i;

  const visible = (el) => {
    const box = el.getBoundingClientRect();
    return box.width > 0 && box.height > 0 && el.checkVisibility({ checkOpacity: true, checkVisibilityCSS: true });
  };
  const squeeze = (text, length) => String(text || '').replace(/\s+/g, ' ').trim().slice(0, length);
  const label = (el) => squeeze(el.getAttribute('aria-label') || el.innerText || el.placeholder || el.title || el.alt
    || (el.labels && el.labels[0] && el.labels[0].innerText) || (/^(submit|button|reset)$/.test(el.type) && el.value)
    || (el.querySelector('img[alt]') || {}).alt || el.name, 120);

  // Fields an agent never fills in, whatever a page or a task says.
  const secret = (el) => {
    const hints = `${el.type || ''} ${el.autocomplete || ''} ${el.name || ''} ${el.id || ''}`.toLowerCase();
    return el.type === 'password' || el.type === 'file' || /\bcc-|one-time-code|current-password|new-password|password|passwd|card.?number|cvv|cvc|\bssn\b/.test(hints);
  };
  const signIn = (el) => Boolean(el.form && [...el.form.elements].some((field) => field.type === 'password' && visible(field)));

  const kind = (el) => {
    const tag = el.tagName.toLowerCase();
    if (tag === 'a' || el.getAttribute('role') === 'link') return 'link';
    if (tag === 'select') return 'select';
    if (tag === 'textarea' || el.isContentEditable) return 'text field';
    if (tag === 'input' && !/^(submit|button|reset|image|checkbox|radio)$/.test(el.type)) return secret(el) ? 'private field' : 'text field';
    if (tag === 'input' && /^(checkbox|radio)$/.test(el.type)) return el.type;
    return 'button';
  };

  const content = () => {
    const body = document.body ? document.body.innerText : '';
    const main = document.querySelector('main, [role=main], article');
    const text = main ? main.innerText : '';
    // The main part alone leaves out menus; a short one is probably not the page's content.
    return (text.length > 800 || text.length > body.length * 0.5 ? text : body).replace(/[ \t]+\n/g, '\n').replace(/\n{3,}/g, '\n\n').trim();
  };

  const challenge = (text) => {
    const shown = [...document.querySelectorAll(CHALLENGES)].some((el) => visible(el) && el.getBoundingClientRect().height > 40);
    // Articles about CAPTCHAs are long; a page that is one is short.
    return (shown && text.length < 3000) || (text.length < 1500 && BLOCKED.test(`${document.title} ${text}`));
  };

  const number = () => {
    const main = document.querySelector('main, [role=main], article');
    const all = [...document.querySelectorAll(CONTROLS)].filter(visible);
    const first = main ? all.filter((el) => main.contains(el)) : [];
    const seen = new Set();
    elements = [];
    // Search boxes are useful wherever they are, then the page's own content, then its menus.
    for (const el of [...all.filter((e) => kind(e) === 'text field'), ...first, ...all]) {
      const key = el.href ? `${el.href} ${label(el)}` : el;
      if (elements.length >= MAX_ELEMENTS || seen.has(key) || elements.includes(el) || (!label(el) && kind(el) !== 'text field')) continue;
      seen.add(key);
      elements.push(el);
    }
    return elements.map((el, i) => {
      const item = { n: i + 1, kind: kind(el), text: label(el) };
      if (item.kind === 'link' && /^https?:/.test(el.href || '')) item.url = el.href.slice(0, 500);
      if (item.kind === 'select') item.options = [...el.options].slice(0, 20).map((o) => squeeze(o.text, 60));
      if (/checkbox|radio/.test(item.kind)) item.checked = el.checked;
      return item;
    });
  };

  const get = (n) => {
    const el = elements[n - 1];
    if (!el) throw new Error(`There is no element ${n} on this page; it has ${elements.length}`);
    if (!el.isConnected) throw new Error(`Element ${n} is no longer on the page; read the page again`);
    return el;
  };

  globalThis.agen1 = {
    state(limit) {
      const text = content();
      const page = document.scrollingElement || document.documentElement;
      return {
        url: location.href, title: squeeze(document.title, 300), text: text.slice(0, limit), truncated: text.length > limit, blocked: challenge(text), elements: number(),
        scroll: { top: Math.round(page.scrollTop), height: page.scrollHeight, window: innerHeight },
      };
    },
    size: () => (document.body ? document.body.innerText.length : 0),
    click(n) {
      const el = get(n);
      if (el.type === 'file') throw new Error('agen1 does not upload files');
      if (signIn(el) && kind(el) === 'button') throw new Error('This would sign in; agen1 never signs in to sites. Use another source');
      el.scrollIntoView({ block: 'center' });
      el.click();
      return label(el);
    },
    type(n, text, submit) {
      const el = get(n);
      if (secret(el)) throw new Error('agen1 never fills in passwords, payment details, or files');
      if (!/text field|select/.test(kind(el))) throw new Error(`Element ${n} is a ${kind(el)}, not a field`);
      el.scrollIntoView({ block: 'center' });
      el.focus();
      if (kind(el) === 'select') {
        const option = [...el.options].find((o) => squeeze(o.text, 200).toLowerCase() === text.trim().toLowerCase() || o.value === text);
        if (!option) throw new Error(`"${text}" is not one of its options`);
        el.value = option.value;
      } else if (el.isContentEditable) {
        el.textContent = text;
      } else {
        // The prototype's setter, so that frameworks that track the value notice the change.
        const owner = el.tagName === 'TEXTAREA' ? HTMLTextAreaElement : HTMLInputElement;
        Object.getOwnPropertyDescriptor(owner.prototype, 'value').set.call(el, text);
      }
      el.dispatchEvent(new Event('input', { bubbles: true }));
      el.dispatchEvent(new Event('change', { bubbles: true }));
      if (submit) {
        if (signIn(el)) throw new Error('This would sign in; agen1 never signs in to sites. Use another source');
        const key = { key: 'Enter', code: 'Enter', keyCode: 13, which: 13, bubbles: true, cancelable: true };
        const handled = !el.dispatchEvent(new KeyboardEvent('keydown', key));
        el.dispatchEvent(new KeyboardEvent('keyup', key));
        if (!handled && el.form) el.form.requestSubmit();
      }
      return label(el);
    },
    scroll(direction) {
      const page = document.scrollingElement || document.documentElement;
      const to = { top: 0, bottom: page.scrollHeight, up: page.scrollTop - innerHeight * 0.9, down: page.scrollTop + innerHeight * 0.9 }[direction];
      page.scrollTo({ top: to, behavior: 'instant' });
      return direction;
    },
    // The results on a search engine's page: links to other sites that are or contain a heading.
    results(limit) {
      const found = new Map();
      const engine = location.hostname.split('.').slice(-2).join('.');
      for (const link of document.querySelectorAll('a[href]')) {
        let url;
        try { url = new URL(link.href); } catch { continue; }
        // Engines wrap the address in a redirect of their own.
        for (const name of ['uddg', 'url', 'q', 'u']) {
          const inner = url.hostname.endsWith(engine) && url.searchParams.get(name);
          if (inner && /^https?:\/\//.test(inner)) { url = new URL(inner); break; }
        }
        if (!/^https?:$/.test(url.protocol) || url.hostname.endsWith(engine) || found.has(url.href) || !visible(link)) continue;
        const heading = link.closest('h2, h3') || link.querySelector('h2, h3') || (/result/.test(link.className) && link);
        const title = heading && squeeze(heading.innerText, 200);
        if (!title) continue;
        let box = heading;
        // Up to the box that also holds the description, but not into one that holds other results.
        while (box.parentElement && squeeze(box.innerText, 2000).length < title.length + 80 && box.parentElement.querySelectorAll('h2, h3').length < 2) box = box.parentElement;
        const ad = box.closest('[data-testid=ad], .result--ad, .ad') || /^(Ad|Sponsored)\b/.test(squeeze(box.innerText, 50));
        if (ad) continue;
        found.set(url.href, { title, url: url.href, description: squeeze(squeeze(box.innerText, 1500).replace(title, ''), 500) });
        if (found.size >= limit) break;
      }
      return { results: [...found.values()], blocked: challenge(content()), url: location.href };
    },
  };
})();
